# ScoutIndex 阶段 G · Layer-ahead 配对测试

用[一键脚本](scoutindex_g_ab.py)测量改用当前层输入后，固定真实 Decode 批量下 TPOT、稳定步时和吞吐的变化。两组均使用本分支同一提交的 P1 配置。脚本只启动单机 TP4 Decode 和假 Prefill 客户端，不启动或连接真实 Prefill、Router。

| 组 | `SGLANG_INDEX_LAYER_AHEAD` | 后续 20 个 CSA 的评分输入 |
| --- | --- | --- |
| A，`ahead1` | 1 | 使用前一个 CSA 的输入和目标层投影参数，提前计算目标层 Index Q 和评分权重 |
| B，`ahead0` | 0 | 使用当前层归一化 Q-LoRA 和当前输入，计算当前层 Index Q 和评分权重 |

两组都保留首个 CSA 在 GPU 评分、后续层图内交接、TP 局部投影和三项 P1 CPU 优化。关闭跨层预测时仍保留同层并行。两组选择的 Top-K 和 KV 命中率可能不同，差值包含这些影响。假 Prefill 只能评估性能。核验精度需要另用相同的真实输入和历史 KV，对照原版 HiSparse 的 Top-K、logits 和任务指标。

## 1. 在 gpuq 四卡作业中运行

使用 DeepSeek-V4-Flash-0731、支持 AMX 的双 socket 主机和已安装依赖的仓库环境。在仓库根目录执行以下命令，先设置模型路径。整个 A/B 在同一次 gpuq 分配内完成。保持工作树不变，旧版下游脚本中关闭绑核和清空 NUMA 映射的修改也应去掉。

```bash
set -euo pipefail
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731
export LAB="${LAB:-/tmp/scoutindex-g}"
export FAKE_PORT="${FAKE_PORT:-30011}"
mkdir -p "$LAB"
RUN="$(mktemp -d "$LAB/layer-ahead-XXXXXXXX")"
AB=benchmark/kernels/scoutindex_g_ab.py
printf '结果目录 %s\n' "$RUN"
printf 'gpuq 分配 %s\n' "${CUDA_VISIBLE_DEVICES:?请在 gpuq 四卡作业内执行}"
git log -1 --oneline
nvidia-smi topo -m
lscpu -e=CPU,CORE,SOCKET,NODE

# 按上述拓扑和 gpuq 的 rank 顺序设置，每个节点两个 rank。
CPU=(--threads 20 --node-map 0,0,1,1)
python "$AB" run --out "$RUN/main" "${CPU[@]}" --dry-run
python "$AB" run --out "$RUN/main" "${CPU[@]}" | tee "$RUN/main.log"
```

- `CUDA_VISIBLE_DEVICES` 必须来自 gpuq，支持四个互异的数字 ID 或四个完整 GPU UUID。保留分配顺序，不设置 `D_GPUS`、`DECODE_GPUS` 或相对卡号。缺失、无效、重复或运行中分配变化会报错。
- `--node-map` 的四项按本地 rank 排列。节点号和 socket 号可能不同。两个节点各分配两个 rank，默认每节点需要 40 个可用物理核。若机器拓扑不同，例如 rank 交错分配，可用 `--node-map 0,1,0,1`。确保两个节点都在作业的 CPU 和内存允许范围内。
- 两组都设置 `SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1`、`SGLANG_AUTO_NUMA_BIND=0`，Index K 和评分 worker 沿用相同 NUMA 放置。检查各组 `D.log` 的 `C4 Index K and scoring local rank`。若 `mbind` 不可用，检查本地首次触页的警告和实际页分布。
- `--dry-run` 只打印命令。正式运行的 `--out` 必须是新目录。每个 BS 先跑 A 再跑 B，每组重新启动 D 并捕获图，只关闭该组自行启动的进程。默认 5 档 × 2 组 × 3 轮，共 10 次启动、30 轮。

| 固定项 | 设置 |
| --- | --- |
| BS 和 cap | 64、128、192、256、304，逐档设置 `--max-running-requests` 和 `--cuda-graph-max-bs-decode` 等于目标 BS |
| 负载 | 单波请求，输入 32768，前缀 32512，后缀 256，输出 512。每个 BS 和每组都从 seed 11000、11001、11002 开始 |
| 服务 | TP4，FlashMLA，FP8 E4M3，page 256，静态显存比例 0.8，extra slots 64，shared，target/min context 36864，Top-K 512，D 不传 SWA 比例 |
| 评分 | `target_main`、`in_graph`、`SGLANG_DSV4_C4_FIRST_CSA_GPU=1`，AMX、AVX-512 Top-K、batch 和 P1 全开。C4 KV 预取关闭，保留正常换入 |
| 主测 | `scheduler`，每轮先单独预热 1 个请求。检验请求与 token 总数、准入、实际 limit 和连续稳定窗口 |

只想先看单个档位，可在主测命令中追加 `--bs 304`。按需用 `--reverse` 调换启动顺序，差值方向始终为 B 减 A。复核和诊断各用新目录。

```bash
# 可选，交换顺序复核
python "$AB" run --out "$RUN/reverse" "${CPU[@]}" --bs 304 --reverse

# 可选，诊断两组实际图结构和等待时间，默认只跑 304 档
python "$AB" run --out "$RUN/layers" "${CPU[@]}" --layers --every 17
```

## 2. 判读配对结果

先看 `main/summary.csv`，再看 `main/paired.csv`。每组的 `plan.json`、`trials.csv`、`groups.csv`、`D.log` 和逐轮日志在 `main/bs<BS>/ahead{1,0}/`。根目录 `ab.json` 记录提交、分配、顺序、NUMA、负载和采样设置。

| 列 | 读法 |
| --- | --- |
| `qualified / planned` | 默认应为 3/3。任一侧缺轮、未通过校验或无稳定窗口，保留逐轮状态，该档不汇总差值，程序返回非零 |
| `ahead1_*`、`ahead0_*` | 各自的单轮值，在汇总表中取中位数 |
| `delta_tpot_mean_ms`、`delta_tpot_p95_ms` | 按 BS 和 seed 配对，每轮计算 B − A，再取中位数。正值表示用当前层输入更慢 |
| `tpot_ratio`、`tpot_delta_pct` | 逐对计算 B/A、100 × (B/A − 1)，再取中位数。1.25 倍对应增加 25% |
| `tpot_slower_pairs` | 该档 TPOT 均值变慢的配对数，方向不一致时建议反序复核 |
| `delta_step_ms`、`delta_step_p95_ms` | 稳定 Decode 连续发批间隔的均值和 p95 配对差 |
| `throughput_delta_pct` | 稳定窗口内 `d_tok_s` 的配对变化率，负值表示吞吐下降 |

每轮去掉首尾各 32 次发批，要求目标 BS 下无排队、回撤或空闲，至少连续 128 个步间隔。稳定吞吐按真实 BS × 1000 / 平均步时毫秒估算。客户端 TPOT 和稳定步时应分别报告。若 304 档无法分配或实际 limit 被下调，保留失败记录，使用新目录选择双方均可运行的档位。固定 cap 的数据不能证明最大并发提升。

## 3. 逐层诊断与离线复算

`--layers` 同时打开层采样和 GPU 模型标记。只在相同诊断方式下比较等待和图结构。吞吐及 TPOT 以主测为准。

- 检查 `paired.csv` 的 `ahead1_graph_breaks_max`、`ahead0_graph_breaks_max` 和对应的 `graph_segments_max`。按默认模型与配置，预期两组每次回放均为 **1 个主机断点、2 个图段**。这里读取每轮所有采样 rank 和步的最大值，计入整张图的主机回调。图内等待 Top-K 的次数单独理解。各组 `trials.csv` 也保留最小值。若出现额外断点，应先排查回退路径。
- 每个 rank 均应有 21 个 CSA，首层在 GPU。A 预期 20 次 `predicted` 和 20 次 `staged_next`，B 均为 0。模型标记分别应有 20 个 `predict_ms` 或 20 个 `index_query_ms`。304 行图下每个 rank 应投影 76 行。脚本检查图内输入标记、投影行数、AMX 和绑核，详见各轮 `layers.txt` 及 `trials.csv` 的 `reason`。
- 比较 `sum_layer_max_gap_ms_p50`、`max_rank_d2h_wait_ms_p50`、`max_rank_tp_gather_ms_p50`，再结合 `max_rank_service_ms_p50`、`max_rank_score_ms_p50`、`q_wait_ms_p50` 和 `period_ms_p50`。CPU 和 GPU 的区间可能重叠，不能直接相加估计收益。

以下命令不启动服务，也不需要 GPU 分配。重新配对只需保留 `ab.json` 和各组的 `plan.json`、`trials.csv`。若需要从原始日志重建某组统计，再执行单组 `report`。

```bash
python "$AB" report "$RUN/main"
# 可选，从原始日志重建单组，再重新配对
python benchmark/kernels/scoutindex_p1_g.py report "$RUN/main/bs304/ahead0"
python "$AB" report "$RUN/main"
python -m unittest discover -s benchmark/kernels -p 'test_scoutindex*.py'
```

原有[单组程序](scoutindex_p1_g.py)支持 `run G --variant p1 --layer-ahead 0` 或 `--layer-ahead 1`，默认 0。仅设置外部环境变量会被启动器覆盖。原有[优化拆分实验](scoutindex_p1_g.md)的 `p0/p1` 控制优化组合，与本 A/B 的输入来源开关独立。

PD 部署沿用原 Prefill 启动命令，通用绑核设置只下发给 Decode。Prefill 即使继承上述 C4 开关，也会跳过跨层预测连接和首层 GPU Index K 的额外预算及分配。真实 PD Decode 启动脚本保持当前层输入默认值。
