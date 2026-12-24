# ScoutIndex P1 阶段 G 复测

适用于包含 P1 优化的 ScoutIndex，P0 基线提交为 `08045dafc4`，P1 优化提交为 `62e94b099b`。两组在同一份代码上切换开关，无需切换提交。仅运行 DeepSeek-V4-Flash-0731 的 TP4 Decode，传输后端为 `fake`，客户端使用 `--fake-prefill`。脚本不会启动、重启或连接 Prefill、Router。现有 PD Prefill 启动参数保持原样。

要测取消跨层预测的性能代价，请使用[阶段 G Layer-ahead 配对测试](scoutindex_g_ab.md)。本文的 P0/P1 分组用于拆分优化收益。

本分支的阶段 G 和 PD Decode 脚本默认使用 `SGLANG_INDEX_LAYER_AHEAD=0` 和 `SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph`。阶段 G 单组程序可用 `--layer-ahead 1` 启用跨层预测，保持双 socket NUMA 绑核。默认每层 CSA 用本层的归一化 Q-LoRA 和输入计算索引 Q 与权重。首层在 GPU 评分，后续层通过独立流异步复制当前 Q 和权重，同时写入本层 K。GPU 在图内等待 CPU 返回历史 Top-K，再合并本步新写入的槽位。CPU 等待当前 Q、GPU 等待评分的时间可能增加。与旧版跨层预测比较时，Top-K 和缓存命中率也可能不同。

本轮先回答两个问题。固定真实 Decode BS 后，P1 是否降低稳定步时和 TPOT？如果 CPU 服务时间缩短，节省的时间是否体现在吞吐上？固定上限 290、最高测试档 288 的结果不能证明最大并发已经提升。

## 1. 部署

在 gpuq 分配的四卡作业内，从仓库根目录运行[一键脚本](run_scoutindex_g.sh)或[启动、压测及统计程序](scoutindex_p1_g.py)。沿用上轮的 Python、CUDA、AMX 和模型环境，按实际情况调整模型路径和结果目录。默认本地端口为 30011。

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731
export LAB=/tmp/scoutindex-g
echo "${CUDA_VISIBLE_DEVICES:?请在 gpuq 四卡作业内运行}"
export FAKE_PORT=30011
export G=benchmark/kernels/scoutindex_p1_g.py
mkdir -p "$LAB"
git branch --show-current
git log -1 --oneline
```

阶段 G 和 [PD Decode 启动脚本](launch_scoutindex_p0.sh) 都直接沿用 `CUDA_VISIBLE_DEVICES` 的原始顺序，忽略旧的 `D_GPUS` 和 `DECODE_GPUS`。要求四个互异的数字编号或四个互异的完整 GPU UUID。缺失、重复或格式错误时，脚本会在启动服务前退出。不要在作业内重写 gpuq 下发的值。

按分配顺序核对 NUMA 映射。默认每个 NUMA 节点供两个 rank 分别使用 20 个物理核。若实际拓扑不同，直接用 Python 程序传入对应的 `--node-map`。先用 `DRY_RUN=1` 检查启动命令，再开始复测。

```bash
DRY_RUN=1 bash benchmark/kernels/run_scoutindex_g.sh
bash benchmark/kernels/run_scoutindex_g.sh
```

默认依次运行 `p0`、`p1`。每组使用一个新 D 服务，结束后脚本只关闭自己启动的服务进程组。每组 3 个 BS × 3 轮，合计 18 轮。脚本输出新建的 `$LAB/p1-G-XXXXXXXX` 目录。首看该目录下的 **comparison.csv**，再看各组的 `peaks.txt`、`groups.csv` 与 `trials.csv`。无需复制原始四份 rank 日志。

若只需核对选卡和预取开关，可在无 GPU 的主机上运行 `python benchmark/kernels/test_scoutindex_gpuq.py`。该测试使用模拟服务，不加载模型。

| 固定项 | 设置 |
| --- | --- |
| 输入 / 输出 | 32768 / 512，单波请求，1 组共享前缀 32512，后缀 256 |
| BS / cap / extra slots | 96、256、288 / 290 / 64 |
| 线程 / NUMA | 每 rank 20，0,0,1,1，固定物理核 |
| 缓存 | shared，target 和 min 均为 36864，page 256，FP8 E4M3，显存比例 0.8，D 不传 SWA 比例 |
| 评分 | 首层 CSA 在 GPU，其后 20 层由 CPU 评分，AMX、batch、AVX-512 Top-K 开启 |
| C4 KV 预取 | 所有组默认关闭，保留正常 KV 换入 |
| 测量 | 主对比仅开 scheduler，每组从 11000 开始按相同顺序递增，逐轮配对 |

## 2. 开关和分组

阶段 G 会清理继承的相关环境变量，再按 `--variant` 和 `--kv-prefetch` 写入 D 的环境。仅在需要复现预取开启的配置时，给 Python 程序传入 `--kv-prefetch 1`。对比历史数据前，核对两组 `plan.json` 或 `groups.csv` 中的 `kv_prefetch` 是否一致。改变开关后需要重启 D 并重新捕获图。

真实 PD 部署下，`launch_scoutindex_p0.sh` 默认关闭 C4 KV 预取，可在该命令前加 `SGLANG_DSV4_C4_KV_PREFETCH=1` 显式开启。Prefill 保持原启动命令，即使继承该变量也不会创建 C4 预取流或分配对应的缓冲区。

| 组 | 开启的优化 | 适用范围 |
| --- | --- | --- |
| `p0` | 四项全部关闭 | 同一提交下的基线 |
| `local` | `SGLANG_DSV4_C4_LOCAL_PREDICTION` | 在当前 CSA 的索引 Q-B 和权重投影前按 TP 切行，保留全局 K 写入和索引汇合 |
| `lut` | `SGLANG_DSV4_CPU_INDEXER_SHORT_LUT` | 对称 FP8 表只查正半表，再恢复符号 |
| `pipeline` | `SGLANG_DSV4_CPU_INDEXER_PIPELINE` | 连续、干净 K 区间双缓冲，复用 AMX tile 配置 |
| `fused` | `SGLANG_DSV4_CPU_INDEXER_FUSED_QUERY` | FP8 Q 直接打包为 BF16，权重解包并入评分线程组 |
| `cpu` | `lut + pipeline + fused` | 仅 CPU 三项 |
| `p1` | `local + cpu` | 本轮完整优化 |

如需拆分收益，可用下面一条命令**替代**默认的两组对比。所有组合仍然只跑 G。

```bash
bash benchmark/kernels/run_scoutindex_g.sh p0 local cpu p1
```

## 3. BS 288 逐层诊断

先比较同一套诊断开关下的 P0 和 P1。`--model-timing` 设置 `SGLANG_DSV4_C4_MODEL_TIMING=1`，要求同时指定 `--trace layers`。即使未采样，额外的 GPU 计时 kernel 也会随图回放。判断吞吐时采用第 1 节的 scheduler 数据。若要与旧的逐层结果保持同一口径，去掉 `--model-timing`。

```bash
(
  set -eu
  run="$(mktemp -d "$LAB/layers-G-XXXXXXXX")"
  printf '逐层结果 %s\n' "$run"
  for v in p0 p1
  do
    python "$G" run G --variant "$v" --out "$run/$v" \
      --cap 290 --bs 288 --ol 512 --repeat 3 --seed 11000 \
      --trace layers --model-timing --every 17 --threads 20 --node-map 0,0,1,1
  done
)
```

- `groups.csv` 汇总各轮，`trials.csv` 保留单轮 p50、p95 和实际分支命中率。每个 `wave-o512-c288-r*/` 下的 `layers.txt` 给出该轮概要，`gpu_layers.csv` 按模型物理层号列出 GPU 各段计时。
- 核对每轮的 21 层 CSA、0 次预测和 4 个 rank。启用模型计时时，每个 rank 应记录 20 次当前层索引投影（`index_query_ms`），首层 GPU 评分单独计时。288 行图下 P0 每 rank 投影 288 行，P1 为 72 行。以实际 graph bucket 为准，若 bucket 为 290，则四个 rank 分别为 73、73、73、71 行。
- 日志分析会剔除开头 3 个完整样本。AMX 回退、所启用的 CPU 路径完全未命中、投影行数不符、模型索引投影计时不全时，该轮标记失败，原因写入 `trials.csv`。若命中率不足 100%，检查脏槽、页面布局与通用路径回退。
- `score_ms` 是各 rank 评分总时长的中位数，`max_rank_score_ms` 取最大值。融合打包后部分原本在评分计时之外的工作移入评分区间。跨版本优先看 `max_rank_service_ms`、`service_spread_ms`、`sum_layer_max_gap_ms` 和 `period_ms`。
- `gpu_index_query_ms` 与 `gpu_index_compress_ms` 已包含在 `gpu_csa_attn_ms` 内。`gpu_boundary_ms` 包含归一化和部分通信。`gpu_mlp_ms` 覆盖 MLP 调用。CPU 和 GPU 时间有重叠，不能将各项相加估算可回收步时。

可单独检查开启 KV 预取的影响，仍然只跑 G。保留相同档位与 seed 顺序以便配对。

```bash
(
  set -eu
  run="$(mktemp -d "$LAB/prefetch-G-XXXXXXXX")"
  for pf in 0 1
  do
    python "$G" run G --variant p1 --out "$run/pf-$pf" --kv-prefetch "$pf" \
      --cap 290 --bs 288 --ol 512 --repeat 3 --seed 11000 --trace scheduler
  done
)
```

## 4. 判读与限制

- 只比较 `valid=stable=planned=3` 的档位。脚本检查请求数和 token 总量、预热及准入、D 上限，去掉首尾各 32 次发批，在目标 BS 无排队、无回撤、无空闲、连续发批的最长区间上要求至少 128 个步间隔。
- `d_tok_s` 按真实 BS × 1000 / 平均发批间隔毫秒估算，`step_ms` 为该区间的平均发批间隔，`tpot_mean_ms` 为客户端 TPOT。三轮分别计算后取中位数。先看 P1 对 P0 的 `throughput_delta_pct`、`step_delta_ms` 和 TPOT，再检查 p95。历史 54.596 ms 来自逐层采样，不能直接当作本轮 scheduler 基线。
- 如果 CPU 服务时间显著下降而步时及 TPOT 持平，只能认定 CPU 余量增加。若 `local` 有收益、`p1` 无收益，分开检查 CPU 三项及 GPU 等待。
- 这轮没有扩大缓存容量或准入上限。假 Prefill 隔离了 P 供给和 PD 传输，也不能验证真实模型输出质量。局部投影改变 GEMM 行数，需留意量化舍入和选择边界。真实 GPU、AMX 的吞吐和端到端数值一致性需在目标机器验证。
