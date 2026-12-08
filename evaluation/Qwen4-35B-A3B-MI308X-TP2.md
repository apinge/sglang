# Qwen4-35B-A3B PTPC FP8 / MI308X TP2 开发记录

更新日期：2026-12-08。当前状态：**MI308X TP2 已启动并通过推理验证**。普通 TP2 GSM8K 为 **198/200（99.0%）**，MTP 为 **197/200（98.5%）**，均 0 请求错误。

服务状态：按用户要求，本次启动的所有服务均已停止，GPU 4、5、6、7 的本任务服务进程已清理，等待用户手动启动。默认脚本仍使用物理 GPU **4、5**、`http://127.0.0.1:30804`、served model `Qwen4-35B-A3B`，SDMA 关闭。`server.pid` / `server-mtp.pid` 仅保留为历史记录。

## 目标与约束

- 模型：`/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16`，保留原始 checkpoint。
- SGLang：`/opt/sglang`，分支 `qwen4_v0.5.21`，起点 `7771df60fc`。
- AITER：`/opt/aiter`，起点 `6f3c963d`，已有 MI308X PTPC FP8 TP2 tuning。
- 只使用物理 GPU 4、5 跑 TP2；6、7 可供后续实验。GPU 0 有其他用户任务。
- 使用系统 `/usr/bin/python`，不创建 venv，不盲目更新 PyTorch/ROCm。
- 用户确认本地 `qwen4_v0.5.21` 为基线，并要求启动禁用 SDMA。脚本显式设置 `SGLANG_QWEN4_SP_SDMA_RS/AG/AG_MOE=0`、`MORI_ENABLE_SDMA=0`。
- 保留进入任务前的 pyproject 修改和 HIP 生成文件；原始工作区记录位于 `/opt/qwen4-enablement/preexisting-sglang*`。

## 环境

- AMD Instinct MI308X，gfx942，每卡约 192 GiB。
- Python 3.10.12；torch `2.12.0+rocm7.14.0.git6bbd260`；HIP `7.14.60850`。
- transformers 5.12.1；compressed-tensors 0.19.0；sglang-kernel 0.4.7。
- amd-aiter `0.1.1.dev2792+g6f3c963da`；PyHIP `1.0.1.dev515+g92089302e`；FlyDSL 0.3.2。

## 社区参考与判断

- 分支：https://github.com/sammysun0711/sglang/tree/perf/qwen4-35b-a3b-sglang
- 拉取时 tip：`0cdd6a356605547746c22cf90155a11a1d8f1333`，本地只读 ref `community/qwen4-35b-a3b`。
- `51324247b5`：Qwen4 MoE/dense 名称归一化、KV FP4 round-trip。是模型语义支持，不只是性能选项。
- `8cc91759f3`：QSA chunked-prefill 的 compress-ratio 对齐。
- `cf8051f4e5a6a7339d4f005e2af05bb2f05559de`：HIP HC combine+norm 融合和大 prefill mix；原始 patch 留于 `/opt/qwen4-community-cf8051f4.patch`。
- 社区 cookbook 的已验证配置为 MI355X BF16 TP1，不能视为本机 MI308X PTPC FP8 TP2 验证结果。
- 本地分支与社区分支跨多个重构，仅按需移植，避免覆盖已有 MI308X/AITER 优化。

## 模型特征

`qwen4_moe` / `Qwen4MoeForConditionalGeneration`，40 层，hidden size 2048，HC 4 路、lowrank 256；256 experts、top-8，expert intermediate 512；每四层一层 full/QSA attention；PLE 位于 layer id 2、BF16、128 shards；MTP 为 BF16。

现有 PyHIP GR read 仅接受 `(HC, hidden, lowrank)=(4,2560,320)`，不适用于本模型；需要保留正确 fallback。

## 验证与产物

启动日志和验证结果持续写入 `/opt/qwen4-enablement/`。完成后在此补全启动命令、修改列表、推理结果和限制。

- 配置适配最终仅注册本次所需的 Qwen4 MoE 别名：4 passed，日志 `logs/config-tests-final.log`。早期含 dense 配置测试的结果为 5 passed；本次不引入 dense 模型运行支持。
- 原生 `Qwen4Tokenizer` 与 `Qwen4VLProcessor` 在 transformers 5.12.1 可加载，无需升级。
- 第一轮启动发现 `--tokenizer-path .../tokenizer-compat` 只有 tokenizer，不提供多模态 processor，导致 `TokenizersBackend has no attribute tokenizer`。已改为模型根目录、原生 Hugging Face tokenizer，保留模型自带聊天模板。
- 单卡内核试验仅用 GPU 6，主服务固定 GPU 4、5。社区 HC combine+norm 和 prefill mix 均通过 BF16 数值对照；MI308X 的性能取舍见下表。

## 已完成的适配

1. 配置读取：接入社区 `51324247b5` 的名称归一化，原始模型文件不修改；Qwen4 默认启用 KV FP4 round-trip，旧 Qwen4-Exp 保留原有默认值。
2. KV 语义：调用本地已有 `attention/dsv4/torch_quant.py::fake_quant_compressed_kv`，在 Q/K norm + RoPE 后、attention 前处理 K/V。KV 存储仍为 BF16，这不是 `--kv-cache-dtype fp8`。
3. QSA 调度：移植 `8cc91759f3` 的 compress-ratio 对齐，包含 `ignore_eos` 的 chunked-prefill admission。48 项调度测试、30 个 subtests 通过。
4. QSA 分发：原 PyHIP prefill 分发限定 query heads `(12,6,3)`；加入本模型 TP2 的 8 heads。已在 GPU 6 对 33/256/2051/4097 token 与 FP32 attention 参考对照，最大绝对误差约 0.005。
5. HC：从 `cf8051f4` 移植 combine+norm，仅用于 attention→MLP 的无 PLE 更新边界、rows≤32。保留其他路径；4 项集成数值测试通过。
6. 原生聊天消息：`Qwen4Tokenizer` 用 Python 渲染，缺少 Jinja 模板。原逻辑默认将 content 转成字符串，导致图片被静默丢弃；现在识别该 tokenizer 并保留 OpenAI 结构化 parts。55 项模板测试、67 个 subtests 通过。文本字符串输入保持原有处理。

HC CUDA Graph 微基准（GPU 6、BF16、HC=4/hidden=2048/lowrank=256；单位 µs）：

| rows | 原 combine + norm | 融合 combine + norm |
|---:|---:|---:|
| 1 | 7.52 | 3.51 |
| 7 | 8.11 | 3.83 |
| 32 | 8.53 | 4.52 |
| 128 | 18.49 | 25.50 |
| 512 | 25.34 | 33.78 |

社区 prefill mix 在 2048 rows 为 262→236 µs，但 8192 rows 为 713→855 µs；未接入生产路径。微基准不是端到端吞吐承诺，记录见 `results/hc-graph-bench.json`。

## 启动脚本

新脚本：`/opt/sglang/evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh`。

```bash
bash /opt/sglang/evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh
```

脚本现支持 `TP_SIZE=2` 或 `TP_SIZE=4`，默认 `TP_SIZE=2`、`MTP=1`；`MTP=0` 关闭推测解码。默认可见 GPU 保留为 `4,5,6,7`，TP2 可用 `QWEN4_GPU_IDS=4,5` 显式限定用卡。端口 30804，仅本机监听；32K context、64K token pool、32 并发；PLE BF16 在 GPU；SDMA 关闭。下文历史成绩来自 TP2 的 target-only 与 MTP 独立验证，未测 TP4 准确率。

```bash
# TP4 + MTP（默认开启）
TP_SIZE=4 bash /opt/sglang/evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh
# 重现 TP2 target-only 配置
TP_SIZE=2 MTP=0 QWEN4_GPU_IDS=4,5 bash /opt/sglang/evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh
```

## GSM8K：用户指定的现有评测脚本

使用 `/opt/sglang/evaluation/run_gsm8k.sh`，其入口是本地 `/opt/sglang/python/sglang/test/run_eval.py`。新增便捷包装脚本固定源码路径与 Qwen4 的服务默认值，不修改原有 evaluator：

```bash
# 服务已启动时运行；默认新建带时间戳的结果目录。
bash /opt/sglang/evaluation/run_qwen4_35b_a3b_tp2_gsm8k.sh

# 与本次 target-only 完全相同的评测参数；另选目录避免覆盖已有报告。
PYTHONPATH=/opt/sglang/python:/opt/aiter \
HIP_VISIBLE_DEVICES=4,5 CUDA_VISIBLE_DEVICES=4,5 \
BENCH_HOST=127.0.0.1 BENCH_PORT=30804 BENCH_SERVED_MODEL=Qwen4-35B-A3B \
GSM8K_OUTPUT_DIR=/opt/qwen4-enablement/results/gsm8k-rerun \
bash /opt/sglang/evaluation/run_gsm8k.sh

# MTP 实例示例（需在另一个终端启动，与默认服务使用不同 GPU/端口）。
QWEN4_GPU_IDS=6,7 PORT=30806 MTP=1 \
bash /opt/sglang/evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh
QWEN4_GPU_IDS=6,7 BENCH_PORT=30806 \
bash /opt/sglang/evaluation/run_qwen4_35b_a3b_tp2_gsm8k.sh
```

固定参数：200 examples、5 shots、512 client threads；服务器最大 32 running requests；chat API；temperature=0、top_p=1、max_tokens=16384、`--strict`。未覆盖 thinking，使用模型自带默认值。数据文件 `/models/benchmark_datasets/gsm8k/test.jsonl`。

| 模式 | GPU | 准确率 | 完成 / 请求错误 | 评测耗时 | 输出 token/s |
|---|---|---:|---|---:|---:|
| TP2 target-only | 4,5 | 198/200 = **99.0%** | 200 / 0 | 68.29 s | 541.91 |
| TP2 + EAGLE MTP 3/1/4 | 6,7 | 197/200 = **98.5%** | 200 / 0 | 78.05 s | 540.93 |

MTP 每请求平均接受长度 3.4306，min 2.7600，max 3.8627。两组在同机不同 GPU 上并行测试；以上吞吐是 GSM8K 此次负载的观测，不是独立性能 benchmark，也不是 1319 题全量成绩。不同批调度和数值路径可能造成逐题输出差异，本次没有宣称 target/MTP bitwise 相同。

- 汇总与逐题 HTML：`results/gsm8k-target-200/gsm8k.json`、`gsm8k.html`；MTP 同名文件位于 `results/gsm8k-mtp-200/`。
- 评测日志：`logs/gsm8k-target-200.log`、`logs/gsm8k-mtp-200.log`。
- 服务配置快照：`results/target-server-info.json`、`results/mtp-server-info.json`。
- GSM8K 在图片消息修复前完成；评测使用纯文本字符串，图片修复不改变这些输入的编码路径。

## 最终验收与交付

- Target-only 与 MTP 均通过 14/14 HTTP 检查：中英文、算术、代码、13253-token 长输入跨 8192-token chunk、8 路并发、红色图片、SSE 流式结束。
- 图片检查同时要求正确颜色词和超过 100 个输入 token，避免把“没有收到图片”的文字误判为通过。早期 `target-smoke.json` / `mtp-smoke.json` 仅用于排错，最终结果以 `target-final-smoke.json` / `mtp-final-smoke.json` 为准。
- Decode CUDA Graph 在 target-only 验证启用；MTP target verify、draft decode/extend graphs 完成捕获并实际用于推理。
- 相关自动化测试：config 4 + scheduler 48 + HC 4 + template 55 = **111 passed**，另有 **97 subtests passed**。不是全仓库测试。
- `bash -n`、Python 编译检查、`git diff --check` 通过；AITER 源码工作区无修改。运行中产生的 AITER JIT 构建缓存保留。
- 源码变更整理到本地分支 `feat/qwen4-35b-a3b-mi308x-tp2`；由用户自行推送。既有 pyproject/HIP 生成文件改动保留在工作区，不包含在该分支的新提交中。
- 便携补丁：`/opt/qwen4-enablement/qwen4-mi308x-tp2.patch`，仅包含本次改动，排除进入任务前的 pyproject/HIP 文件变更。
- 环境、版本、模型 config SHA256：`/opt/qwen4-enablement/environment.json`。
- 最终启动日志：`logs/startup-05-final-target.log`、`logs/startup-06-final-mtp.log`；最终服务参数快照 `results/*-server-info-final.json`。

本次验收范围为上述 32K context 的文本/图片和 MTP 路径。未对 1M context、视频、工具调用、prefix cache 或 PLE offload 做专项验收；当前脚本关闭 radix cache、不开 PLE offload。
