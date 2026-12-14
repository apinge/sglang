from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)

        self._gr_read_enabled = False
        self._gr_read_weights = None
        self._gr_read_fn = None
        # Used only for logging and tracking the number of packaging runs in test statistics
        self._gr_read_pack_count = 0
        # (folded merged weight, packed weights) for aiter's GR op; see gr_aiter.
        self._aiter_gr = None

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                device=torch.get_device_module().current_device(),
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                device=torch.get_device_module().current_device(),
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None

            from sglang.srt.layers.gr_read_pyhip import (
                PyHIPGRReadMethod,
                get_pyhip_ops,
                supports_pyhip_gr_read,
            )

            if supports_pyhip_gr_read(self):
                get_pyhip_ops()  # Fail before checkpoint loading if installation is missing.
                self._gr_read_enabled = True
                self.quant_method = PyHIPGRReadMethod()
                self.input_mix_weight_down.weight.weight_loader = (
                    self._load_gr_read_weight
                )
                self.input_mix_weight_up.weight.weight_loader = (
                    self._load_gr_read_weight
                )

        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                device=torch.get_device_module().current_device(),
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )

        if use_mix and not self._gr_read_enabled:
            from sglang.srt.layers.gr_aiter import AiterGRMethod, supports_aiter_gr

            if supports_aiter_gr(self):
                self.quant_method = AiterGRMethod()

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

    def _apply(self, fn, recurse=True):
        if self._gr_read_weights is not None:
            raise RuntimeError(
                "Moving packed PyHIP GR read weights requires a fresh model and graphs"
            )
        if self._aiter_gr is not None:
            raise RuntimeError(
                "Moving packed aiter GR weights requires a fresh model and graphs"
            )
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def _load_gr_read_weight(self, param, loaded_weight):
        if self._gr_read_weights is not None:
            raise RuntimeError(
                "Reloading packed PyHIP GR read weights requires a fresh model and graphs"
            )
        if param.shape != loaded_weight.shape:
            raise ValueError("GR checkpoint weight shape mismatch")
        param.copy_(loaded_weight)

    def mix(
        self, hyper_input: torch.Tensor, *, normalized: Optional[torch.Tensor] = None
    ):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        if normalized is None and self._aiter_ready(hyper_input):
            # The residual pair carries this module's inject logits, not the
            # normed input: the combine needs only those.
            _, mixed_input, inj = self._aiter_op().flydsl_gr_two_stage_mix(
                hyper_input, *self._aiter_args(), **self._aiter_kwargs()
            )
            return mixed_input, (hyper_input, inj)

        if normalized is not None:
            hyper_input_normed = normalized
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        return self._mix_normed(hyper_input_normed), (hyper_input, hyper_input_normed)

    # aiter's FlyDSL GR op (MI308X decode). Its mix also returns this module's
    # inject logits, so the residual pair is (hyper_input, logits) instead of
    # (hyper_input, normed); `_aiter_inj` tells the two apart.
    def _aiter_ready(self, hyper_input: torch.Tensor) -> bool:
        return (
            self._aiter_gr is not None
            and 0 < hyper_input.shape[0] <= self.quant_method.max_rows
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.is_contiguous()
        )

    @staticmethod
    def _aiter_op():
        from sglang.srt.layers.gr_aiter import aiter_gr_ops

        return aiter_gr_ops()

    def _aiter_args(self):
        w_inject = getattr(self, "block_inject_weight", None)
        return (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None if w_inject is None else w_inject.weight,
            self.hc_count,
            self.config.rms_norm_eps,
        )

    def _aiter_kwargs(self):
        folded, packed = self._aiter_gr
        return {"w_down_merged": folded, "fold_w": True, "packed_weights": packed}

    def _aiter_inj(self, residuals) -> Optional[torch.Tensor]:
        logits = residuals[1]
        if logits is None or logits.shape[-1] != self.hc_count:
            return None
        return logits

    def combine_and_mix(
        self, block_output: torch.Tensor, residuals, next_hc: "GatedResidual"
    ):
        """This combine fused with `next_hc.mix` in one aiter op, or None.

        Returns `(mixed, residuals)` like `next_hc.mix(self.combine(...))`.
        """
        hyper_input = residuals[0]
        inj = self._aiter_inj(residuals)
        if (
            inj is None
            or not next_hc._aiter_ready(hyper_input)
            or next_hc.hc_count != self.hc_count
            or block_output.dtype != torch.bfloat16
            or not block_output.is_contiguous()
        ):
            return None
        r2, mixed_input, inj_next = (
            self._aiter_op().flydsl_gr_two_stage_combine_and_mix(
                hyper_input,
                block_output,
                inj,
                *next_hc._aiter_args(),
                **next_hc._aiter_kwargs(),
            )
        )
        return mixed_input, (r2, inj_next)

    def can_mix_rows(self, hyper_input: torch.Tensor) -> bool:
        """Whether `mix_rows` (in-place norm on row slices) applies."""
        return (
            self.config.hc_per_branch_norm
            and self.hc_norm._jit_group_size is not None
            and hyper_input.is_cuda
            and hyper_input.dtype in (torch.bfloat16, torch.float16)
        )

    def mix_rows(
        self, hyper_input: torch.Tensor, *, normed_out: torch.Tensor, rows: slice
    ) -> torch.Tensor:
        """`mix` for one row range: writes the normed rows into `normed_out[rows]`
        and returns the mixed rows; norm and mix are per token."""
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )

        normed = normed_out[rows]
        grouped_gemma_rmsnorm(
            hyper_input[rows],
            self.hc_norm.weight,
            self.hc_norm._jit_group_size,
            self.hc_norm.variance_epsilon,
            out=normed,
        )
        return self._mix_normed(normed)

    def _mix_normed(self, hyper_input_normed: torch.Tensor) -> torch.Tensor:
        if self._gr_read_weights is not None:
            mixed_input = self._gr_read_fn(hyper_input_normed, *self._gr_read_weights)
        elif self._gr_read_enabled:
            raise RuntimeError("Model loader did not prepare PyHIP GR read weights")
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        return mixed_input

    def can_combine_rows(self, dtype: torch.dtype, residuals) -> bool:
        """Whether `combine_rows` (the JIT kernel on row slices) applies."""
        hyper_input, hyper_input_normed = residuals
        return (
            self._jit_combine_ok
            and self._aiter_inj(residuals) is None
            and hyper_input.is_cuda
            and dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == dtype
            and hyper_input_normed.dtype == dtype
            and self.block_inject_weight.weight.dtype == dtype
        )

    def combine_rows(
        self,
        block_output_rows: torch.Tensor,
        residuals,
        *,
        out: torch.Tensor,
        rows: slice,
    ) -> None:
        """`combine` for one row range, written into `out[rows]`; the gate is
        per token, so row ranges are independent."""
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine

        hyper_input, hyper_input_normed = residuals
        hc_combine(
            block_output_rows,
            hyper_input[rows],
            hyper_input_normed[rows],
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
            out=out[rows],
        )

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals,
        next_norm: GroupedGemmaRMSNorm,
    ):
        """Fuse the next HC norm only where no PLE/residual update intervenes."""
        from sglang.srt.layers.hc_triton import (
            hc_combine_norm,
            hc_combine_norm_supported,
        )

        hyper_input, hyper_input_normed = residuals
        if (
            torch.version.hip is not None
            and self._aiter_inj(residuals) is None
            and block_output.is_cuda
            and next_norm.group_size == self.hidden_size
            # MI308X: 3.5-4.5 us at 1-32 rows versus 7.5-8.5 us separately.
            # At 128+ rows the existing combine and norm are faster.
            and 0 < hyper_input.shape[0] <= 32
            and self.block_inject_weight.weight.dtype == block_output.dtype
            and next_norm.weight.dtype == block_output.dtype
            and hc_combine_norm_supported(
                block_output, hyper_input, hyper_input_normed, self.hidden_size
            )
        ):
            return hc_combine_norm(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                next_norm.weight,
                next_norm.variance_epsilon,
                self.hc_count,
                self.hidden_size,
            )
        return self.combine(block_output, residuals), None

    def combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        hyper_input, hyper_input_normed = residuals
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        inj = self._aiter_inj(residuals)
        if inj is not None:
            return self._aiter_op().flydsl_gr_two_stage_combine(
                hyper_input,
                block_output.contiguous(),
                inj,
                self.hc_norm.weight,
                self.hc_count,
                self.config.rms_norm_eps,
            )

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
