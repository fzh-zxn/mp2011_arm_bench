# MP2011 ARM64 CPU 基准

在 GitHub 的**真实 ARM64 机器**上跑 MP2011 对比组的 CPU 推理代码，
用来给「DCIM vs 树莓派」这个对比提供一个**实测**的 ARM 数据点。

## 这个仓库在干什么

`agent_cpu.py` 是与板上对比页配套的 CPU 推理节点，支持两种实现：

| engine | 实现 | 代表 |
|---|---|---|
| `numpy` | `m1 @ col` im2col + GEMM | 常见 Python 科学计算栈 |
| `torch` | `F.conv2d` | 深度学习框架 CPU 推理 |

网络是 tiny：9→64(3×3) → 7(1×1)，输入 256×341×9，整图约 **0.49 GMAC**。
两种实现输出逐位一致（已在板子上验证 87296 像素 0 差异）。

`bench_offline.py` 用固定种子生成输入，重复多轮取**中位数**，
输出机器信息和耗时 JSON。

## 怎么跑

推到 GitHub 后自动触发（`.github/workflows/bench.yml`），
也可以在 Actions 页面手动点 `Run workflow`。

矩阵跑 `threads=1` 和 `threads=4` 两组，对应单核 / 多核。

结果看两处：
- job 日志里的 `RESULT` 行
- Actions 页面右上角的 Artifacts（`bench_result.json`）

## 重要：这不是树莓派 5 的数字

GitHub 托管的 `ubuntu-24.04-arm` 是 **Neoverse 系**服务器核心
（如 Neoverse N2/V2），比树莓派 5 的 Cortex-A76 更新、更多核、内存带宽更大。

所以它的正确用途是**建立上界**：

- 如果连这台更快的 ARM 机器都比 DCIM 慢 → 树莓派 5 只会更慢，结论成立
- 如果它比 DCIM 快 → 说明结论对这个假设敏感，必须拿到真树莓派 5

不能把这个结果直接写进对比页当作「树莓派 5 实测」。

## 为什么仓库里没有图像数据

原始 `images_u8.npy` 有 188 MB，不适合进仓库。
**性能只取决于张量形状，与像素取值无关**，所以基准用 `rng.integers` 生成
同形状同类型的输入。正确性已在板子上用真实图像逐像素验证过。

## 本地跑（任何机器）

```bash
pip install numpy
# 可选：pip install torch --index-url https://download.pytorch.org/whl/cpu

AGENT_THREADS=1 BENCH_REPEATS=7 python bench_offline.py
```

线程数只能通过环境变量传 —— `agent_cpu.py` 在 `import numpy` **之前**
读取该变量，否则 BLAS 已经按默认线程数初始化了。

## 已知限制

- `weights.json` 是当前线上权重（shift 9/10，1/64 量化），换权重需同步更新
- 单次 CI 结果受 runner 型号、邻居负载影响；看中位数和 σ，别看单次
- torch 安装约 200 MB，只装 CPU 版
