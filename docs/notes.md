# OptForge 学习与实战速查卡（人话版）

> 原则：**语法拼写查旧代码就行，不用死背；真正要留在脑子里的是下面这些底层直觉。**

---

## 一、现代 C++20 核心直觉（Phase 1）

1. **RAII（资源绑在对象的生死上）**
   - 构造函数借资源（`::operator new` / `cudaMalloc`），析构函数还资源（`::operator delete` / `cudaFree`）。
   - 不管提前 `return` 还是抛异常，离开作用域自动释放，绝不泄漏。
   - 参考代码：[host_buffer.hpp](../include/optforge/host_buffer.hpp)、[device_buffer.hpp](../include/optforge/cuda/device_buffer.hpp)。

2. **为什么管指针的类必须“禁拷贝、写移动”？（钥匙比喻）**
   - 指针 `data_` 就像**租房钥匙**，析构函数 = **退房拆屋**。
   - **默认拷贝（必须 `= delete`）**：会偷配一把一模一样的钥匙，退出时拆两次房（Double Free 崩溃）；就算深拷贝，大数组手滑复制也会卡死。
   - **移动（Move，`&&`）**：把唯一一把钥匙过户给新对象，然后**立刻把原对象置空（`other.data_ = nullptr`）**，零拷贝且安全。

3. **所有权（`Buffer`）vs 视图（`std::span`）**
   - `HostBuffer` / `DeviceBuffer` 管内存生死；
   - `std::span<T>` 只是“首地址 + 长度”，只管读写，不管释放。

4. **编译期零开销抽象：`constexpr`、`template`、`concept`**
   - **`constexpr`**：能提前在**编译期**算完或决定的事，绝不留到运行时（如 `constexpr kAlignment = 64`、`if constexpr` 裁掉不需要的分支）。
   - **`template`**：把类型当参数（一份代码同时生成 `float` / `double` 版本）。
   - **`concept`**：给模板设门槛（如 `HostObjective` 要求必须有 `value` 和 `gradient`），不满足在门口直接清晰报错。

5. **指针与引用速查（`*` 和 `&`）**
   - 写在**类型里**：`float* p` 是指针（存地址）；`const T& r` 是引用（外号，不拷贝）。
   - 写在**表达式里**：`&a` 取地址；`*p` 解引用（`*(v + i)` 完全等价于 `v[i]`）。

---

## 二、HPC 性能直觉与本机硬件标尺（Phase 2）

1. **先量尺子，再谈优化（Roofline 思维）**
   - 区分 **Compute-bound（算力受限）** vs **Memory-bound（内存带宽受限 / 内存墙）**。
   - 当数据量超出 CPU Cache 跌进主内存后，即使开 20 线程、上 AVX2，也会撞上主板内存带宽天花板。
   - **永远在同一套程序里同台对比基准**（Step 2.3 同台一测才发现：开 `/arch:AVX2` 后编译器自动向量化已经能打平未加 `__restrict` 的手写指令）。

2. **OpenMP & SIMD 速记**
   - **OpenMP**：循环迭代互不依赖 → `#pragma omp parallel for`；多核累加同一个变量 → 加 `reduction(+:sum)` 防数据竞争。（MSVC 要求循环变量用有符号 `std::ptrdiff_t`。）
   - **AVX2 + FMA**：CPU 256 位宽寄存器（`__m256`）一条指令同时算 8 个 `float`；FMA 把 `a * b + c` 融成 1 条指令。

---

## 三、CUDA GPU 编程核心模型（Phase 3）

1. **网格分工与边界保护**
   - `__global__` = CPU 发起、GPU 执行的核函数（返回 `void`），用 `<<<blocks, threads>>>` 启动。
   - 每个线程算自己的全局编号：`i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;`
   - 必须写 **`if (i < n)`**：最后一个 Block 可能会开满多出几个尾巴线程，防止**数组越界**。

2. **GPU 硬件层级与并行规约（怎么安全把几千万个数加成 1 个数？）**
   - 不能让几千万个线程同时直接写 `*out_sum += g * g`（**数据竞争**，会互相覆盖算错）。
   - **三级安全接力**（见 [adam_kernels.cuh](../include/optforge/cuda/adam_kernels.cuh)）：
     1. **Warp 内（32 线程）**：用 `__shfl_down_sync(0xffffffffu, val, offset)` 折半隔空相加（5 步：16→8→4→2→1），汇总到每队 0 号线程；
     2. **Block 内（256 线程 = 8 个 Warp）**：各队 0 号把小计放进片上共享内存 `__shared__ warp_sums[8]` → **`__syncthreads()` 全班等齐（绝不能放 `if` 里！）** → 第 0 小队再折半加成一个整班总和；
     3. **跨 Block（显存全局汇总）**：不同 Block 之间不能直接通信，每个 Block 的 0 号线程调一次 **`atomicAdd(out_sum, block_sum)`** 排好队累加到显存。

3. **异步执行与四大物理区间（你的 RTX 4080 SUPER 实测结论）**
   - `<<<...>>>` 是异步的，精确测 GPU 耗时用 `cudaEvent` + `cudaEventSynchronize`。
   - **小规模（`N = 100k`）**：受限于 Kernel 启动和同步延迟（~45 µs），GPU 未必快过 CPU；
   - **中规模（`N = 1M`, 20 MB）**：命中 RTX 4080 SUPER **64 MB 大 L2 缓存**，飙出 **755 GB/s（34.4x 加速）**；
   - **大规模（`N = 8M / 32M`）**：跌出 L2 撞上 GDDR6X 显存带宽墙（**~666 GB/s**），依然比 CPU 20 线程满载快 **10x～11x**！

---

## 四、本机实测性能总表（RTX 4080 SUPER + 20 线程 CPU）

| 基准项 | CPU 1 核 | CPU 20 线程 (OpenMP) | RTX 4080 SUPER (CUDA) | GPU vs CPU 1 核 |
| :--- | :--- | :--- | :--- | :--- |
| **STREAM Triad 带宽标尺** | `29.9 GB/s` | `55.2 GB/s` | **`666.1 GB/s`** | **22.3x** |
| **Adam `N = 100,000`** (2 MB) | `0.124 ms` | **`0.045 ms`** | `0.050 ms` *(延迟主导)* | `2.5x` |
| **Adam `N = 1,000,000`** (20 MB) | `1.820 ms` | `0.287 ms` | **`0.053 ms` (755 GB/s, L2 命中)** | **34.4x** |
| **Adam `N = 8,000,000`** (160 MB) | `13.579 ms` | `7.105 ms` | **`0.720 ms` (445 GB/s)** | **18.9x** |
| **Adam `N = 32,000,000`** (640 MB) | `56.058 ms` | `33.629 ms` | **`3.040 ms` (421 GB/s)** | **18.4x** |
