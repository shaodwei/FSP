# MGM 2.0 + MI — SIMD / 定点加速版

这是 `mgm-mi-github-updated` 的**独立副本**，在不改动原目录任何文件的前提下，
按照 OpenCV 加速视觉算法的常用做法（定点化、指令集、移位替代除法、
重构数据结构与内存访问）对 MGM 路径聚合与 MI 代价体做了进一步加速。

**原目录 `mgm-mi-github-updated/` 未被修改。** 本目录可独立构建、独立运行，
命令行、参数、输入输出格式与原版完全一致。

## 结果概览

Middlebury Adirondack 四分之一分辨率（718×496，74 个视差标签），
Intel Core i9-14900 / WSL2 / GCC 13.3 / 16 线程，中位墙钟：

| 测度 | 原版 | 本版 | 端到端加速比 | 其中路径聚合 |
|---|---:|---:|---:|---:|
| MI（3 次迭代） | 1.399 s | **0.377 s** | **3.71×** | **5.13×** |
| Census 9×9 | 0.642 s | **0.262 s** | **2.45×** | **5.79×** |
| NCC 9×9 | 0.825 s | **0.421 s** | **1.96×** | **3.83×** |

端到端加速比小于聚合加速比，是因为剩下的时间被代价体构建（尤其 NCC 的积分图）
和图像 I/O 占据，它们不是本次工作的目标。
加速版**单线程**跑 MI 只要 0.70 s，已经快过原版 16 线程。
峰值内存 367 MB → 269 MB（−27%）。

精度：Middlebury v3 train 14 个场景，本版与原版的视差图逐像素比较，
场景平均绝对差 **0.0137 px**（单场景 0.0007 ~ 0.082 px）；对真值的 Bad-2 变化在
−0.069 ~ +0.012 个百分点之间，场景平均 Bad-2 / MAE / RMSE 无可测量变化。
远低于 0.1 px 的允许误差。

退回原实现的配置（见下）输出与原版**逐位相同**；AVX2 内核与可移植整数内核
输出也逐位相同。CMake Release 构建 + 2 个 CTest 测试通过。

完整分析、设计与逐项测量见 **[docs/ACCELERATION_REPORT.md](docs/ACCELERATION_REPORT.md)**。

## 构建与运行

与原版相同：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

```bash
OMP_NUM_THREADS=16 MI_ITER=3 MI_SEED=1 \
  build/mgm -r -73 -R 0 -O 8 -P1 8 -P2 32 \
  -t mi -truncDist 64 -s vfit left.png right.png disparity.tif cost.tif
```

AVX2 / SSE4.1 是**运行时**检测的，二进制在没有 AVX2 的机器上自动退回
SSE4.1 或可移植整数内核，不需要为不同 CPU 分别编译。

## 新增环境变量

| 变量 | 默认 | 含义 |
|---|---:|---|
| `MGM_SIMD_AGG` | 1 | 0 表示完全关闭加速路径，逐位回到原实现 |
| `MGM_SIMD_SCALAR` | 0 | 1 表示忽略 AVX2/SSE4.1，使用可移植整数内核（A/B 校验用） |
| `MGM_SIMD_SHIFT` | 0 | 非 0 时强制指定定点位移量（0 为自动选择） |
| `MGM_SIMD_ROWALIGN` | 16 | 代价体每行标签数的对齐粒度 |
| `MGM_SIMD_PREFETCH` | 4 | 扫描线内软件预取的提前步数 |
| `MGM_PROFILE` | 0 | 1 时向 stderr 输出各阶段耗时 |

原有的 `TSGM`、`TSGM_ITER`、`MI_*`、`CENSUS_NCC_WIN` 等全部保持不变。

## 加速路径的适用条件

满足以下全部条件时使用加速路径，否则**自动、静默地**退回原实现
（此时输出与原版逐位相同）：

- 所有像素共享同一视差范围（`-r/-R`；`-m/-M` 或 `TSGM_ITER>1` 的后续迭代不满足）；
- SGM 势函数（非 `USE_TRUNCATED_LINEAR_POTENTIALS=1`）；
- MGM 正则化级别 `TSGM` 为 1、2 或 4；
- 无图像自适应权重（`-aP2 1`，即默认值）；
- 代价非负，且动态范围允许 ≥ 1/4 的量化步长。

`TSGM_DEBUG=1` 会打印实际选中的内核、标签数、定点比例；
不满足条件时打印退回原因。

## 与原版的关系

- 上游 MGM：Gabriele Facciolo、Carlo de Franchis、Enric Meinhardt，BMVC 2015。
- MI 代价：Hirschmüller, TPAMI 30(2), 2008。
- 许可证与原版一致：[GNU AGPL v3](LICENSE)。
