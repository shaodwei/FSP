# rpctri_turbo

`rpctri` / `rpctri_cpp` 的高吞吐重写。数学契约完全不变：RPC00 90 参数布局、
`(lon, lat, h)` 地面坐标、`(column, row)` 影像坐标、局部米制 Jacobian、列尺度归一化
的 Levenberg–Marquardt、相同的 `Status` / `Flag` 语义。变的只是把同样的运算做得更快。

在同一台 i9-14900、同一组输入、同一组求解参数下，Python API 端到端比 `rpctri_cpp`
快 **4.6×–5.3×**（1 / 2 / 4 线程）；单线程的 `rpctri_turbo` 已经比 4 线程的
`rpctri_cpp` 快 2 倍以上。收敛点数与迭代数中位数完全不变，良态场景下上报的条件数
逐位相同，`xyz` 最大差 5.7e-14 m。详见 [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)。

## 目录

```
include/rpctri_turbo/triangulation.hpp   公开 API（批量 + 便捷 vector 封装）
src/simd.hpp            四路 double 抽象（AVX / 可移植回退）
src/internal.hpp        打包相机布局与导数基的置换表
src/kernel.inl          投影、法方程与 LM 求解器（两个 TU 各实例化一次）
src/kernel_avx.cpp      向量实例（/arch:AVX）
src/kernel_baseline.cpp 可移植实例
src/thread_pool.hpp/cpp 常驻线程池，分块动态调度
src/api.cpp             参数校验、相机打包、CPU 运行期分派
python/module.cpp       零拷贝 pybind11 绑定
python/rpctri_turbo/    Python 包装层
tests/ bench/ tools/    C++ 测试、原生基准、Python 基准与精度对照
```

## 构建（conda `cpp_env`）

```powershell
$conda = "C:\ProgramData\anaconda3\Scripts\conda.exe"
& $conda run -n cpp_env cmake -S rpctri_turbo -B rpctri_turbo\build `
  -G "Visual Studio 17 2022" -A x64 -DRPCTRI_TURBO_PYTHON=ON
& $conda run -n cpp_env cmake --build rpctri_turbo\build --config Release --parallel 4
& $conda run -n cpp_env ctest --test-dir rpctri_turbo\build -C Release --output-on-failure
```

扩展会直接落到 `python/rpctri_turbo/` 旁边，所以把 `rpctri_turbo\python` 放进
`PYTHONPATH` 就能直接 import，不需要额外安装。要正式安装：

```powershell
& $conda run -n cpp_env python -m pip install -e rpctri_turbo\python
```

## Python 用法

接口与 `rpctri` / `rpc_tri` 逐字段兼容，可直接替换：

```python
from rpctri_turbo import SolverOptions, MultiOptions, triangulate_pair, triangulate_multi

result = triangulate_pair(
    left_rpc, right_rpc,
    xy_left, xy_right,             # (..., 2)，(column, row)
    initial=initial_xyz,           # (..., 3)，(lon, lat, height)
    options=SolverOptions(thread_count=4, reproj_tol_px=1e-3),
)
xyz = result.xyz[result.status == 0]

multi = triangulate_multi(
    rpcs, observations,            # (..., views, 2)
    initial=initial_xyz,
    options=MultiOptions(loss="huber", thread_count=4),
)
```

输入数组不需要预先 `ascontiguousarray`：只要一个点内部的分量连续，点与点之间可以是
任意 stride，所以 `observations[:, 0]` 这类切片零拷贝直达 C++。省略 `mask` 时，
"观测有限即参与" 的默认语义在 C++ 内部解析，不再构造中间 NumPy 掩码。

省略 `initial` 时包装层会调用公开的 `rpcfast.localize` 生成初值；生产批量流程建议
上游缓存初值，把这一步移出热路径。

## 数值原理

RPC 把地理坐标归一化为 `X, Y, Z`，用 20 项三次多项式分别算 line / sample 的分子与
分母，再由商法则得到像素对经纬高的解析导数。优化变量是局部东、北、上的米制增量而
不是混合单位的经纬高；法方程做列尺度归一化，再叠加 LM 对角阻尼和显式步长限制。
双像 4 个残差，多像支持 mask、正权重与 Huber IRLS。每个点独立求解，因此按点并行
不产生共享的优化状态，串行与并行结果逐位相同。

三个让实现变快而数学不变的结构性观察：

1. **四个多项式共享一组基。** 把 `line_num / line_den / samp_num / samp_den` 的同名
   系数打包进一个四路向量后，一次向量乘加就推进四个多项式。
2. **三个偏导数共享同一组二次单项式。** 20 项三次基的任意一阶偏导，逐项都是
   `p[0..9] = {1, x, y, z, xy, xz, yz, x², y², z²}` 里的某一项乘以 1、2 或 3。把常数
   折进打包后的系数表，导数就直接从值基里取，既不用第二套单项式，也跳过了 10 个
   结构零。每个视角的多项式部分从 640 次标量乘加降到 50 次向量乘加。
3. **被接受的试探步就是下一次迭代的起点。** LM 接受某个试探点后，该点的法方程刚刚
   算过；参考实现在下一次迭代开头重新算了一遍。直接留用它是逐位等价的，单这一项
   就省掉约三分之一的运行时间。

`AVX` 已经够用（内核不需要任何 AVX2 或 FMA 指令），实测 `/arch:AVX2` 没有增益，
所以选择覆盖面更广的 `/arch:AVX`，并在运行期通过 CPUID + XGETBV 决定用向量内核还是
可移植内核。刻意不做 FMA 收缩：分开的乘加复现标量累加的舍入，并且在现代核心上
2 周期的向量加法延迟让顺序累加链并不比 FMA 链慢。

## 校验

```powershell
$root = (Get-Location).Path
$env:PYTHONPATH = "$root\rpctri_turbo\tools;$root\rpctri_turbo\python;$root\rpctri_cpp\python"
& $conda run -n cpp_env python rpctri_turbo\tools\validate.py     # 逐点对照 rpctri_cpp
& $conda run -n cpp_env python rpctri_turbo\tools\bench.py --threads 1 2 4 --repeats 40
& rpctri_turbo\build\Release\rpctri_turbo_bench.exe 100000 1 2 4  # 原生吞吐
```

`validate.py` 与 `rpc_tri` 逐点比较；`rpc_tri` 此前已与 `rpctri` Numba 参考实现逐元素
一致，因此结论可以传递到参考契约。结果见 [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)
的精度一节。
