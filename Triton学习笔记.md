# Triton 性能优化学习笔记

> 一份从零开始的 Triton 实战学习笔记
> 环境：RTX 4090 (Ada, sm89) + PyTorch 2.8 + Triton 3.4 (triton-windows) + CUDA 12.8
> 学习路线：0 并行思维 → 1 第一个kernel → 2 性能实测 → 3 算子融合 → 4 Softmax → 5 矩阵乘法

---

## 📑 目录

- [一、核心心智模型（最重要）](#一核心心智模型最重要)
- [二、GPU 架构速览](#二gpu-架构速览)
- [三、性能优化两大世界观](#三性能优化两大世界观)
- [四、各课核心知识点](#四各课核心知识点)
  - [第 0 课：GPU 并行思维](#第-0-课gpu-并行思维)
  - [第 1 课：向量加法（5 大核心概念）](#第-1-课向量加法5-大核心概念)
  - [第 2 课：性能实测与内存墙](#第-2-课性能实测与内存墙)
  - [第 3 课：算子融合](#第-3-课算子融合)
  - [第 4 课：Softmax（归约）](#第-4-课softmax归约)
  - [第 5 课：矩阵乘法（优化巅峰）](#第-5-课矩阵乘法优化巅峰)
  - [第 6 课：RMSNorm & LayerNorm（巩固归约）](#第-6-课rmsnorm--layernorm巩固归约)
  - [第 7 课：FlashAttention（终极实战）](#第-7-课flashattention终极实战)
- [五、Triton API 速查表](#五triton-api-速查表)
- [六、代码模板库](#六代码模板库)
- [七、避坑指南](#七避坑指南)
- [八、实测性能数据（RTX 4090）](#八实测性能数据rtx-4090)
- [九、配套代码文件清单](#九配套代码文件清单)
- [十、下一步学习方向](#十下一步学习方向)

---

## 一、核心心智模型（最重要）

> 这是整个 Triton 的地基，理解这一条，其它都顺了。

### 🔑 黄金法则

**写 Triton kernel = 写"一个 Block 的活儿"。你站在"某一个 Block"的视角写代码，不写遍历全部数据的循环。**

```
你写的代码（一份）              GPU 实际执行（N 份副本同时跑）
                              
@triton.jit                   ┌────────┐ ┌────────┐ ┌────────┐
def kernel(...):              │ 副本0   │ │ 副本1   │ │ 副本2   │
    pid = program_id(0)  ──→  │ pid=0  │ │ pid=1  │ │ pid=2  │  ...
    # 处理"我"负责的数据         │ 处理段0 │ │ 处理段1 │ │ 处理段2 │
                              └────────┘ └────────┘ └────────┘
                                同一份代码，pid 不同 → 处理不同数据 = 并行
```

### 关键认知（从 CPU 思维 → GPU 思维）

| ❌ CPU 串行思维 | ✅ GPU 并行思维 |
|----------------|----------------|
| 写 for 循环遍历所有数据 | 启动 N 个 Block，每个认领一小块 |
| 一份代码跑 N 次，pid 依次变化 | N 份副本同时跑，pid 各自固定且不同 |
| "我要算完所有元素" | "我只算我这一块，其余交给别的 Block" |

- **N 个 Block，编号永远是 `0` 到 `N-1`**（就像 Python 的 `range(N)`，取不到 N 本身）
- "循环遍历数据"这件事，被"启动 N 个 Block 并行"给硬件化替代了
- 例外：矩阵乘法等场景，**Block 内部**会有沿某维度的循环（见第 5 课），但那不是"遍历全部数据"

---

## 二、GPU 架构速览

### 为什么 GPU 快？

- **CPU**：少量超强核心，擅长复杂串行逻辑（8 个数学博士）
- **GPU**：海量简单核心，擅长大规模重复运算（10000 个小学生）
- 深度学习 = 海量重复的简单数值运算 → GPU 主场

### GPU 三层并行结构

```
Grid（整个任务）
  └── Block（块）        ← Triton 用 program_id 操作的就是这一层
        └── Thread（线程）← Block 内部的更细粒度，Triton 自动管理（你不用写）
```

> **CUDA vs Triton 的核心区别**：
> - CUDA：你要管 Block，**还要管每个 Thread**（很累）
> - Triton：你**只管 Block**，块内线程怎么分配交给编译器自动优化

### GPU 内存层级（性能优化的地图）⭐

```
寄存器 (Register)    最快，最小      ← tl.dot 计算时用
     ↑↓
共享内存 (SRAM)      很快，很小(~100KB/block)  ← num_stages、tl.dot 子块复用
     ↑↓
L2 缓存             较快           ← grouped ordering 优化的目标
     ↑↓
显存 (DRAM/HBM)      最慢，最大(24GB) ← "内存墙"在这里；load/store 访问的是它
```

**优化的本质：让数据尽量待在更快、更靠上的层级，减少访问慢速显存的次数。**

### 关键硬件概念

- **Compute Capability**：标识 GPU 架构能力。8.9 = Ada Lovelace（RTX 40系）
- **Tensor Core**：专门加速矩阵乘法的硬件单元，一条指令算一个小矩阵乘法，比普通核心快数倍
- **TF32**：TensorFloat32，尾数从 FP32 的 23 位砍到 10 位，精度损失约 0.1%，换取数倍矩阵乘法速度。深度学习广泛使用
- **RTX 4090 关键参数**：显存带宽 ~1008 GB/s，FP32 算力 ~82 TFLOPS，共享内存 ~100KB/block

---

## 三、性能优化两大世界观

> 拿到任何操作，**第一步先判断它属于哪一类**，再决定优化方向。

```
┌──────────────────────────┬──────────────────────────┐
│  Memory Bound（内存受限）  │  Compute Bound（计算受限）  │
├──────────────────────────┼──────────────────────────┤
│ 搬数据 >> 算数据           │ 算数据 >> 搬数据            │
│ 例：加法、激活、Norm、Softmax│ 例：大矩阵乘法、卷积        │
│ 瓶颈 = 显存带宽 (GB/s)     │ 瓶颈 = 算力 (TFLOPS)        │
│ 优化 = 减少显存访问次数     │ 优化 = 提高算力利用率+数据复用│
│ 武器 = 算子融合            │ 武器 = 分块(Tiling)+TensorCore│
│                          │       +autotune+缓存优化    │
└──────────────────────────┴──────────────────────────┘
```

### 判断方法

计算 **计算量 / 数据量** 的比值：
- 向量加法：N 次计算 / 3N 次访问 → 比值小 → Memory Bound
- 矩阵乘法：N³ 次计算 / N² 次数据 → 比值 = N → 越大越 Compute Bound

### 性能优化黄金流程

```
1. 判断：Memory Bound 还是 Compute Bound？
2. 知道天花板：带宽极限(1008 GB/s) 还是 算力极限(82 TFLOPS)？
3. 选武器：融合 / 分块 / 缓存优化 / autotune
4. 测量验证：用 triton.testing.do_bench 实测，别凭感觉！
5. 看相对指标：相对误差、带宽利用率%、TFLOPS%
```

---

## 四、各课核心知识点

### 第 0 课：GPU 并行思维

**一句话**：GPU 靠"海量简单核心 + 同时并行"取胜；Triton 以 Block 为单位思考。

- 核心类比：CPU = 8 个博士排队做题；GPU = 10000 个小学生同时做
- 三层结构：Grid → Block → Thread
- Triton 思想：用 NumPy 式的向量化思维写 GPU 代码，以 Block 为单位

---

### 第 1 课：向量加法（5 大核心概念）

**任务**：`c = a + b`（逐元素相加）

**5 大核心概念**（每个 kernel 都要用）：

| 概念 | 代码 | 作用 |
|------|------|------|
| ① JIT 编译 | `@triton.jit` | 标记这是 GPU kernel |
| ② Block 编号 | `pid = tl.program_id(0)` | "我是第几块" |
| ③ 数据定位 | `offsets = pid*BLOCK_SIZE + tl.arange(0,BLOCK_SIZE)` | "我负责哪些数据" |
| ④ 越界保护 | `mask = offsets < n_elements` | 安全带，防非法访问 |
| ⑤ 显存读写 | `tl.load` / `tl.store` | 读数据 / 写结果 |

**完整骨架**：
```python
@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                          # 我是第几块
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) # 我负责的索引
    mask = offsets < n_elements                          # 越界保护
    a = tl.load(a_ptr + offsets, mask=mask)              # 读
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, a + b, mask=mask)          # 算+写

# 启动：grid = 需要多少个 Block
grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
add_kernel[grid](a, b, c, n_elements, BLOCK_SIZE=1024)
```

**要点**：
- `a + b` 是**整块运算**（1024 个元素同时加），不是单个数字 —— NumPy 向量化思维
- `mask` 处理"数据长度不是 BLOCK_SIZE 整数倍"的情况，几乎每个 kernel 都要写
- `triton.cdiv(a, b)` = 向上取整除法（ceiling division）
- `kernel[grid](...)` 语法：`[grid]` 指定启动多少个 Block

---

### 第 2 课：性能实测与内存墙

**核心结论**：向量加法是 Memory Bound，Triton 和 PyTorch 一样快（都撞内存墙）。

**测速工具**：
```python
ms = triton.testing.do_bench(lambda: my_func(a, b))  # 自动多次运行取中位数
```

**带宽计算**：
```python
# 向量加法每元素 3 次访问(读a,读b,写c)，float32 = 4字节
bandwidth_GBps = size * 3 * 4 / (ms / 1e3) / 1e9
```

**实测三大真相**（RTX 4090）：
1. **Triton ≈ PyTorch**：大数据时两者都 ~870 GB/s（理论 1008 的 86%），撞同一堵墙
2. **小数据慢**：4K 时带宽仅 10 GB/s，因为 kernel 启动开销占主导 → GPU 适合大批量
3. **数据越大带宽越高**：开销被摊薄，逐渐逼近硬件极限

**内存墙的含义**：Memory Bound 操作，性能天花板 = 显存带宽。谁都快不了，因为都在等同一个"搬运工"。

---

### 第 3 课：算子融合

**核心结论**：Triton 通过"融合多个操作为一个 kernel"，让中间结果不落地，实测达到 **2x 加速**。

**任务**：`output = relu((a + b) * c)`

**为什么 PyTorch 慢**：拆成 3 个独立 kernel，中间结果 tmp1/tmp2 反复进出显存
```
PyTorch: 8N 次显存访问（5N读 + 3N写）  → 撞墙 8 次
Triton:  4N 次显存访问（3N读 + 1N写）  → 撞墙 4 次
比例 8N/4N = 2 → 实测 2.02x，完美吻合理论！
```

**融合 kernel 关键**：
```python
@triton.jit
def fused_kernel(a_ptr, b_ptr, c_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)
    tmp = (a + b) * c                       # 中间结果留在寄存器，不写回显存！
    out = tl.where(tmp > 0, tmp, 0.0)       # relu
    tl.store(out_ptr + offsets, out, mask=mask)  # 只写最终结果
```

**要点**：
- 融合减少的不是"计算量"，而是"**数据搬运量**"
- Triton 不是"搬得更快"，而是"**搬得更少**"
- **这是 Triton 在工业界的核心价值**：FlashAttention 就是把 Attention 的巨大中间矩阵不落地
- `tl.where(cond, x, y)` = 条件选择（relu = `where(x>0, x, 0)`）

---

### 第 4 课：Softmax（归约）

**核心结论**：进入二维数据 + 归约操作。Triton 与 PyTorch 基本持平（PyTorch 的 softmax 已高度优化）。

**重要认知**：**用了 Triton 不一定更快**！当 PyTorch 算子已高度优化时，手写未必能赢。Triton 的价值在自定义组合和极致定制。

**关键设计**：**一个 Block 处理一整行**（Block 数 = 行数，`program_id` = 行号）
- 为什么？因为算分母要"看到整行所有元素"求和，必须让整行在同一 Block 内

**safe softmax（防溢出，业界标准）**：
```
softmax_i = exp(xi - max) / Σ exp(xj - max)   # 先减 max，防止 exp 溢出
```

**归约 kernel 关键**：
```python
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                   BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)                        # 我负责第几行
    row_start = in_ptr + row_idx * in_row_stride      # 定位到这一行
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row = tl.load(row_start + col_offsets, mask=mask, other=-float('inf'))  # 屏蔽位填-inf

    row_max = tl.max(row, axis=0)        # 归约1：求行最大值（塌缩成1个数）
    numerator = tl.exp(row - row_max)    # 减max再exp
    denom = tl.sum(numerator, axis=0)    # 归约2：求总和
    out = numerator / denom

    out_start = out_ptr + row_idx * out_row_stride
    tl.store(out_start + col_offsets, out, mask=mask)
```

**三大新概念**：
1. **归约 (Reduction)**：`tl.max(x, axis=0)` / `tl.sum(x, axis=0)` 把"一组数"塌缩成"一个数"（同 NumPy）
2. **stride（步长）**：二维矩阵在显存里是一维连续存储，`stride(0)` = 每行间隔多少元素，用于定位行
3. **`other=-float('inf')`**：mask 屏蔽位置的填充值。填 -inf 妙处：求 max 不被选中、求 exp 得 0

**关联**：LayerNorm = 求均值 + 求方差（两次归约），套路完全相同。

**BLOCK_SIZE 选取**：`triton.next_power_of_2(n_cols)`（≥ 列数的最小 2 的幂）

---

### 第 5 课：矩阵乘法（优化巅峰）

**核心结论**：矩阵乘法是 Compute Bound。通过 grouped ordering + autotune，把大矩阵从 49 TFLOPS 优化到 82 TFLOPS（达 cuBLAS 的 96%）。

**任务**：`C = A @ B`，A:(M,K) B:(K,N) C:(M,N)

#### 5.1 分块原理（三个矩阵都被分块）

```
        K              N                  N
   ┌────────┐    ┌──────────┐      ┌──────────┐
 M │   A    │ @ K│    B     │  =  M│    C     │
   └────────┘    └──────────┘      └──────────┘

每个 Block 负责算 C 的一个方块(BLOCK_M × BLOCK_N)：
  输入 = A 的对应几行(横条) + B 的对应几列(竖条)
  横条/竖条很长(=K)，装不下 → 沿 K 方向再切小块，循环累加
```

| 矩阵 | 分块方式 | 由谁决定 |
|------|---------|---------|
| C（输出） | 切成 BLOCK_M × BLOCK_N 方块 | pid_m, pid_n |
| A（输入） | 取 BLOCK_M 行，沿 K 切成 BLOCK_M × BLOCK_K 小块 | offs_m + K循环 |
| B（输入） | 取 BLOCK_N 列，沿 K 切成 BLOCK_K × BLOCK_N 小块 | offs_n + K循环 |

**数据复用问题**（优化的根源）：相邻 Block 读取重复数据
- Block(0,0) 和 Block(0,1) 共享 A 的同几行
- Block(0,0) 和 Block(1,0) 共享 B 的同几列
- → 如何让重复数据留在缓存里 = 优化关键

#### 5.2 朴素版核心代码

```python
@triton.jit
def matmul_naive_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)   # 二维网格：行块号
    pid_n = tl.program_id(axis=1)   #          列块号
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # 累加器
    for k in range(0, K, BLOCK_K):                     # Block内部沿K循环累加
        # 广播构造二维地址（NumPy 式：列向量 + 行向量）
        a_ptrs = a_ptr + (offs_m[:, None]*stride_am + (k+offs_k)[None, :]*stride_ak)
        b_ptrs = b_ptr + ((k+offs_k)[:, None]*stride_bk + offs_n[None, :]*stride_bn)
        a = tl.load(a_ptrs, mask=(offs_m[:,None]<M)&((k+offs_k)[None,:]<K), other=0.0)
        b = tl.load(b_ptrs, mask=((k+offs_k)[:,None]<K)&(offs_n[None,:]<N), other=0.0)
        accumulator += tl.dot(a, b)                    # tl.dot 自动用 Tensor Core
    c_ptrs = c_ptr + (offs_m[:,None]*stride_cm + offs_n[None,:]*stride_cn)
    tl.store(c_ptrs, accumulator, mask=(offs_m[:,None]<M)&(offs_n[None,:]<N))

# 启动：二维网格
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
```

**朴素版三大新概念**：
1. **二维网格 + 二维 program_id**：`program_id(0)`=行块号，`program_id(1)`=列块号；`grid=(行块数, 列块数)`
2. **广播构造二维地址**：`offs_m[:,None]`（列向量）+ `offs_k[None,:]`（行向量）→ 广播成二维地址矩阵（同 NumPy `a[:,None]+b[None,:]`）
3. **`tl.dot(a, b)`**：矩阵乘法原语，自动调用 Tensor Core + 默认 TF32

**Block 内 K 循环 ≠ 遍历全部数据**：行块/列块之间仍并行，只是每个 Block 内部沿 K 维分批累加。

#### 5.3 两大优化武器

**武器 1：Grouped Ordering（分组排序）—— 优化 L2 缓存**
```python
# 朴素版：行优先扫描 (0,0)(0,1)...(0,127)→(1,0)... 一行扫到底
#   问题：扫一行要读 B 全部列，缓存装不下，下行重读 → 大矩阵崩盘
# 优化版：分组扫小方形区域，A/B 数据高度复用，命中 L2
pid = tl.program_id(axis=0)              # 改用一维 pid
num_pid_m = tl.cdiv(M, BLOCK_M)
num_pid_n = tl.cdiv(N, BLOCK_N)
num_pid_in_group = GROUP_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

**武器 2：`@triton.autotune`（自动调优）—— Triton 杀手锏** ⭐
```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M':128,'BLOCK_N':128,'BLOCK_K':32,'GROUP_M':8}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M':256,'BLOCK_N':128,'BLOCK_K':32,'GROUP_M':8}, num_stages=2, num_warps=8),
        # ... 列出多个候选配置
    ],
    key=['M', 'N', 'K'],   # 尺寸变化时重新调优
)
@triton.jit
def matmul_opt_kernel(...): ...
```
- 你只列候选清单，Triton 首次运行自动全跑一遍，记住最快的，后续直接用
- CUDA 里要手动反复试验改代码重编译；Triton 一个装饰器搞定
- **这是 Triton 让普通人写出媲美专家手调 kernel 的关键**

#### 5.4 关键参数含义

| 参数 | 含义 | 影响 |
|------|------|------|
| BLOCK_M/N/K | 分块尺寸 | 越大复用越好，但占资源越多 |
| GROUP_M | 分组大小（多少行块一组） | 影响 L2 缓存命中率 |
| num_warps | 每个 Block 用多少 warp（线程组） | 并行度 |
| num_stages | 流水线级数（预取深度） | 计算/加载重叠；越大占共享内存越多 |

#### 5.5 优化成果（RTX 4090，公平 TF32 对比）

| Shape (M=N=K) | 朴素版 TFLOPS | 优化版 TFLOPS | cuBLAS TFLOPS | 优化版/cuBLAS |
|---------------|--------------|--------------|---------------|--------------|
| 1024 | 53.4 | 57.5 | 55.9 | **103%** |
| 2048 | 71.5 | 77.2 | 80.7 | 96% |
| 4096 | 73.1 | 82.5 | 84.9 | 97% |
| 8192 | 49.5（崩盘） | **82.2** | 86.0 | 96% |

**关键洞察**：8192 时朴素版崩盘（49 TFLOPS），优化版拉到 82（+66%），因为大矩阵下朴素的"行优先扫描"使 L2 缓存彻底失效，分组排序救回来了。

#### 5.6 TF32 精度验证（重要原则）

```
绝对误差 ~0.04-0.1  ← 看着大，但因为矩阵元素相乘后数值本身就大
相对误差 ~0.077%    ← 真相！正是 TF32 的精度水平（10位尾数 ≈ 2^-10）
```
⚠️ **数值验证原则：看相对误差，别被绝对误差迷惑！**
```python
rel_err = (torch.norm(c_triton - c_ref) / torch.norm(c_ref)).item()  # 用float64作c_ref
# TF32 相对误差 < 5e-3 即 PASS
```

---

### 第 6 课：RMSNorm & LayerNorm（巩固归约）

**核心结论**：RMSNorm（一次归约）和 LayerNorm（两次归约）都是行级归约。Triton 大胜 RMSNorm（3.5x），但仅小胜 LayerNorm（1.x），原因是 PyTorch 有无现成融合 kernel。

#### 6.1 LayerNorm vs RMSNorm（重要区别）

| | LayerNorm（传统，BERT） | RMSNorm（现代，LLaMA/Qwen） |
|---|----------------------|---------------------------|
| 公式 | `(x-mean)/sqrt(var+ε)·γ+β` | `x/sqrt(mean(x²)+ε)·γ` |
| 归约次数 | **2 次**（均值+方差） | **1 次**（均方） |
| 减均值? | 是 | 否 |
| 偏置 β? | 有 | 无 |
| 速度 | 较慢 | 更快 |

> RMSNorm 去掉了"减均值"，认为只做缩放就够 → 更简单更快 → 成为现代大模型主流。

#### 6.2 RMSNorm kernel（一次归约）
```python
@triton.jit
def rmsnorm_kernel(out_ptr, x_ptr, gamma_ptr, x_row_stride, out_row_stride,
                   n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row*x_row_stride + cols, mask=mask, other=0.0)  # 屏蔽位填0(x²不受影响)
    mean_square = tl.sum(x*x, axis=0) / n_cols      # 一次归约：求均方（分母用n_cols非BLOCK_SIZE）
    rms = tl.sqrt(mean_square + eps)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0)
    y = (x / rms) * gamma
    tl.store(out_ptr + row*out_row_stride + cols, y, mask=mask)
```

#### 6.3 LayerNorm kernel（两次归约）
```python
@triton.jit
def layernorm_kernel(out_ptr, x_ptr, gamma_ptr, beta_ptr, x_row_stride, out_row_stride,
                     n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row*x_row_stride + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / n_cols                      # 归约①：均值
    x_centered = tl.where(mask, x - mean, 0.0)             # ⚠️ 屏蔽位强制置0(否则-mean污染)
    var = tl.sum(x_centered*x_centered, axis=0) / n_cols   # 归约②：方差
    rstd = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + cols, mask=mask, other=0.0)
    y = x_centered * rstd * gamma + beta
    tl.store(out_ptr + row*out_row_stride + cols, y, mask=mask)
```

#### 6.4 两次归约的坑 ⚠️
```python
# 错误：屏蔽位读进来是0，但 0 - mean = -mean ≠ 0，会污染方差求和
x_centered = x - mean
# 正确：用 mask 把屏蔽位强制置0
x_centered = tl.where(mask, x - mean, 0.0)
```
- 凡是"第二次归约用到第一次归约结果"时，都要注意屏蔽位
- RMSNorm 无此坑（算 x²，屏蔽位 0²=0 不影响）

#### 6.5 性能规律（核心经验）⭐⭐

| 算子 | Triton vs PyTorch | 原因 |
|------|-------------------|------|
| 融合 relu((a+b)*c) | **2x** | PyTorch 多步拼凑 |
| Softmax | 持平 | PyTorch 已优化融合 |
| **RMSNorm** | **3.5x** | PyTorch 多步拼凑(无专门算子) |
| LayerNorm | 1.0~1.4x | PyTorch 已优化融合(F.layer_norm) |

**🔑 黄金判断法则：Triton 能否赢 PyTorch，看 PyTorch 有无"专门的融合 kernel"**
```
✅ 能大赢：PyTorch 用多算子"拼凑"（每步落地显存）
   → RMSNorm、自定义激活组合、链式 (a op b op c)
❌ 难赢：PyTorch 已有高度优化的单一融合算子
   → softmax、layer_norm、matmul(cuBLAS)、conv(cuDNN)
```
→ **实际工程中，用 Triton 主要为了融合"PyTorch 没有现成实现的操作组合"。**

---

### 第 7 课：FlashAttention（终极实战）

**核心结论**：把 `softmax(Q@Kᵀ/√d)@V` 融合成一个 kernel，用 online softmax 分块计算，完整的 (N,N) 中间矩阵 S 永不落地显存。实测省显存 65~257 倍，速度快最高 3.5 倍。

#### 7.1 标准 Attention 的痛点
```
Attention = softmax(Q@Kᵀ/√d) @ V   （Q,K,V 均为 (N,d)）
痛点：中间矩阵 S = Q@Kᵀ 是 (N,N)，随 N² 爆炸
  N=8192  → S 占 268 MB
  N=32768 → S 占 4.29 GB（单个中间矩阵就爆显存！）
痛点本质：巨型 S 反复进出显存（呼应第2/3课"显存是瓶颈"）
```

#### 7.2 核心算法：Online Softmax（边分块边更新）
传统 softmax 需"看整行"才能算 max 和 sum → 无法分块。
Online softmax 维护三个状态，每来一个新块就动态更新：
```
维护：m(最大值)、l(指数和)、o(加权输出)
每来一个新块：
  ① m_block = max(新块)
  ② m' = max(m, m_block)              # 更新全局最大值
  ③ α = exp(m - m')                   # 修正系数（核心！）
  ④ p = exp(s_block - m')             # 新块指数
  ⑤ l = l·α + sum(p)                  # 旧的打折 + 新的
     o = o·α + p@v_block
  ⑥ m = m'
全部处理完：输出 = o / l
```
**修正系数原理**：`exp(x-m') = exp(x-m)·exp(m-m')`，发现更大 max 时旧值统一乘 α(≤1) 修正。
**口诀**：发现更大的 max，就把旧账本打个折(乘 α)，再记上新账。

#### 7.3 FlashAttention kernel 结构（双层分块）
```
外层并行（不同 Triton Block）：每个 Block 处理一块 Q 行(BLOCK_M 行)
内层循环（online softmax）：遍历所有 K/V 块(BLOCK_N 行)，动态更新 m/l/o
```
关键代码片段：
```python
@triton.jit
def flash_attention_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, ..., scale,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    # 读这块 Q（常驻）
    q = tl.load(...)  # (BLOCK_M, BLOCK_D)
    # online softmax 三状态（向量，每行一个）
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for start_n in range(0, N, BLOCK_N):          # 内层：遍历 K/V 块
        k = tl.load(...); v = tl.load(...)
        s = tl.dot(q, tl.trans(k)) * scale        # ①算分数子块(用即弃)
        s = tl.where(offs_n[None,:] < N, s, -float("inf"))
        m_block = tl.max(s, axis=1)               # ②online softmax 更新
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)               # 修正系数
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)     # 旧打折+新
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new
    acc = acc / l_i[:, None]                       # 归一化
    tl.store(...)
```

#### 7.4 实测成果（RTX 4090，教学版 BLOCK=32）

显存节省：
| N | 标准Attn峰值 | Flash峰值 | 节省 |
|---|------------|-----------|------|
| 1024 | 17.2 MB | 0.3 MB | 65.5x |
| 4096 | 135.3 MB | 1.0 MB | 129x |
| 8192 | 539.0 MB | 2.1 MB | **257x** |

速度：N=4096 时 **3.48x**（标准 0.50ms → Flash 0.14ms）

#### 7.5 技能融会贯通
FlashAttention 综合运用：二维分块(第5) + tl.dot/TensorCore(第5) + 归约(第4/6) + safe softmax(第4) + 算子融合(第3) + online softmax(本课) + mask/load-store(第1) + 共享内存限制处理(第5)。

#### 7.6 新 API
- `tl.trans(x)`：矩阵转置
- `tl.maximum(a, b)`：逐元素取大（用于 `max(m, m_block)`）
- `tl.full(shape, value, dtype)`：创建填充指定值的张量（如初始化 m_i 为 -inf）

#### 7.7 坑
- `d` 较大(如128)时 BLOCK_D 大 → Q/K/V 子块共享内存超限 → 调小 BLOCK_M/BLOCK_N（如 32）
- 生产级 Flash 还需处理：反向传播、因果掩码(causal mask)、更优分块调优

---

## 五、Triton API 速查表

### 索引 / 定位
| API | 说明 |
|-----|------|
| `tl.program_id(axis)` | 当前 Block 在第 axis 维的编号（0/1/2） |
| `tl.num_programs(axis)` | 第 axis 维总共有多少 Block |
| `tl.arange(start, end)` | 生成 [start, end) 的序列（end-start 必须是 2 的幂） |
| `tl.cdiv(a, b)` | 向上取整除法（kernel 内用），等价 `triton.cdiv`（host 端用） |

### 内存读写
| API | 说明 |
|-----|------|
| `tl.load(ptr + offsets, mask=, other=)` | 从显存读，mask 屏蔽越界，other 填充屏蔽位 |
| `tl.store(ptr + offsets, val, mask=)` | 写回显存，mask 屏蔽越界 |

### 计算
| API | 说明 |
|-----|------|
| `tl.dot(a, b)` | 矩阵乘法（自动用 Tensor Core + TF32） |
| `tl.exp(x)` / `tl.log(x)` / `tl.sqrt(x)` | 逐元素数学函数 |
| `tl.where(cond, x, y)` | 条件选择（relu = `where(x>0, x, 0)`） |
| `tl.maximum(x, y)` / `tl.minimum(x, y)` | 逐元素取大/小 |
| `tl.zeros(shape, dtype)` | 创建全 0 张量（如累加器） |
| `tl.full(shape, value, dtype)` | 创建填充指定值的张量（如初始化为 -inf） |
| `tl.trans(x)` | 矩阵转置（如 Q@Kᵀ 中的 Kᵀ） |
| `tl.where(cond, x, y)` | 条件选择 |

### 归约（塌缩成单值）
| API | 说明 |
|-----|------|
| `tl.max(x, axis=)` | 沿 axis 求最大值 |
| `tl.sum(x, axis=)` | 沿 axis 求和 |
| `tl.min(x, axis=)` | 沿 axis 求最小值 |

### Host 端（Python 侧）
| API | 说明 |
|-----|------|
| `triton.cdiv(a, b)` | 向上取整除法（算 grid 用） |
| `triton.next_power_of_2(n)` | ≥ n 的最小 2 的幂（算 BLOCK_SIZE 用） |
| `triton.testing.do_bench(fn)` | 测速，返回毫秒（自动取中位数、剔除预热） |
| `kernel[grid](args, BLOCK=...)` | 启动 kernel，grid 是 Block 数（元组） |

### 装饰器
| 装饰器 | 说明 |
|--------|------|
| `@triton.jit` | 标记 GPU kernel（必须） |
| `@triton.autotune(configs=, key=)` | 自动调优，从 configs 选最快，key 变化时重调 |
| `triton.Config({...}, num_stages=, num_warps=)` | 一组候选配置 |

### 关键修饰
- `BLOCK_SIZE: tl.constexpr` —— 编译期常量（影响代码生成的参数都要标 constexpr）
- `tl.float32` / `tl.float16` / `tl.int32` —— 数据类型

### 广播构造二维索引（核心技巧）
```python
offs_m[:, None]   # → 列向量 [[0],[1],[2]]
offs_n[None, :]   # → 行向量 [[0,1,2]]
offs_m[:,None]*stride_m + offs_n[None,:]*stride_n  # → 二维地址矩阵
```

---

## 六、代码模板库

### 模板 1：逐元素操作（Element-wise）
```python
@triton.jit
def elementwise_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    out = x * x   # ← 在这里替换你的逐元素运算（融合多步！）
    tl.store(out_ptr + offs, out, mask=mask)

def run(x):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    elementwise_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
```

### 模板 2：行级归约（Row-wise Reduction，如 Softmax/LayerNorm）
```python
@triton.jit
def row_reduce_kernel(out_ptr, in_ptr, row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * row_stride + cols, mask=mask, other=0.0)
    # ← 在这里做归约：tl.max / tl.sum / 均值方差等
    result = x / tl.sum(x, axis=0)   # 示例：归一化
    tl.store(out_ptr + row * row_stride + cols, result, mask=mask)

def run(x):  # x: (rows, cols)
    rows, cols = x.shape
    out = torch.empty_like(x)
    row_reduce_kernel[(rows,)](out, x, x.stride(0), cols,
                               BLOCK_SIZE=triton.next_power_of_2(cols))
    return out
```

### 模板 3：矩阵乘法（带分组 + autotune，生产级骨架）
> 见 `lesson5_p2_optimized.py`，直接复制改用即可。要点：
> - autotune configs 适配硬件共享内存（4090 约 100KB/block）
> - grouped ordering 提高 L2 命中
> - 用 float64 验证相对误差

---

## 七、避坑指南

### 🐛 Windows 环境坑
| 坑 | 解决 |
|----|------|
| `pip install triton` 装不上 | Windows 用 `pip install triton-windows==3.4.*` |
| 版本不匹配 | PyTorch 2.8 ↔ Triton 3.4；PyTorch 2.7 ↔ Triton 3.3 |
| cmd 里 `python -c "..."` 报引号错误 | 把代码写成 .py 文件再运行 |
| cmd 里 `"pkg<3.5"` 报错 | 用 `pkg==3.4.*`（避开 `<` `"` 特殊字符） |
| conda 不在 PATH | 直接用环境的 python.exe 全路径，或先 cd 进环境目录 |

### 🐛 Triton 编程坑
| 坑 | 解决 |
|----|------|
| `tl.arange(0, N)` 报错 | N 必须是 2 的幂；用 `next_power_of_2` |
| 忘写 mask → 非法访问/结果错 | 数据长度非 BLOCK_SIZE 整数倍时必须加 mask |
| `device_print` 报 "not ascii" | GPU print 只支持英文，且一次只能跟一个变量 |
| `out of resource: shared memory` | 减小 BLOCK_M/N/K 或 num_stages（超过硬件上限） |
| exp 溢出变 inf | softmax 先减 max（safe softmax） |
| 矩阵乘法"结果不对" | 先看**相对误差**！~0.1% 是 TF32 正常现象，非 bug |

### 🐛 性能认知坑
| 误区 | 真相 |
|------|------|
| "手写 Triton 一定比 PyTorch 快" | 否！PyTorch 常用算子（softmax等）已高度优化 |
| "向量加法能优化得飞快" | 否！Memory Bound，撞带宽墙，谁都一样 |
| "小数据也能跑满 GPU" | 否！启动开销占主导，GPU 适合大批量 |
| "用了 Tensor Core 看绝对误差" | 看相对误差；TF32 必然有 ~0.1% 误差 |
| "Block 越大越好" | 否！受共享内存/寄存器限制，要 autotune 找最优 |

---

## 八、实测性能数据（RTX 4090）

> 硬件基准：显存带宽 ~1008 GB/s，FP32 算力 ~82 TFLOPS

### 向量加法（Memory Bound）
- 大数据带宽：Triton ≈ PyTorch ≈ **870 GB/s**（理论 86%）
- 小数据(4K)：仅 ~10 GB/s（启动开销主导）
- 结论：撞内存墙，两者持平

### 算子融合 relu((a+b)*c)（Memory Bound）
| 规模 | Triton(ms) | PyTorch(ms) | 加速 |
|------|-----------|-------------|------|
| 16M | 0.32 | 0.62 | 1.92x |
| 64M | 1.24 | 2.46 | 1.98x |
| 256M | 4.84 | 9.76 | **2.02x** |

### Softmax（Memory Bound，PyTorch 已优化）
- Triton ≈ PyTorch（0.9x ~ 1.2x），基本持平

### RMSNorm（Memory Bound，PyTorch 无专门融合算子）
| 规模 | Triton(ms) | PyTorch(ms) | 加速 |
|------|-----------|-------------|------|
| 4096x1024 | 0.043 | 0.083 | 1.95x |
| 16384x4096 | 0.631 | 2.175 | 3.45x |
| 8192x8192 | 0.616 | 2.160 | **3.51x** |

### LayerNorm（Memory Bound，PyTorch 已优化 F.layer_norm）
- Triton 仅 1.0~1.4x（PyTorch 已融合，难大幅超越）

### 矩阵乘法（Compute Bound）
- 优化版达 cuBLAS 的 **96%~103%**（见 5.5 表）
- 8192 大矩阵：优化使性能 +66%（49→82 TFLOPS）

---

## 九、配套代码文件清单

> 路径：`C:\Users\Public\triton_learning\`

| 文件 | 内容 |
|------|------|
| `check_env.py` | 环境检查（PyTorch/Triton/GPU） |
| `verify_triton.py` | 验证 Triton 能在 GPU 跑 kernel |
| `lesson1_vector_add.py` | 第1课：向量加法 |
| `experiment_pid.py` | 实验：观察各 Block 的 pid（理解并行） |
| `lesson2_benchmark.py` | 第2课：性能基准测试 |
| `lesson2_plot.py` | 第2课：带宽曲线图 |
| `lesson3_fusion.py` | 第3课：算子融合对比 |
| `lesson3_plot.py` | 第3课：融合对比图 |
| `lesson4_softmax.py` | 第4课：Softmax（归约） |
| `lesson5_matmul_naive.py` | 第5课：朴素矩阵乘法 |
| `lesson5_verify_rigorous.py` | 第5课：float64 严格验证 |
| `lesson5_p2_step1/2.py` | 第5课：朴素版 vs cuBLAS 对比 |
| `lesson5_p2_optimized.py` | 第5课：优化版（grouped+autotune）⭐ |
| `lesson6_rmsnorm.py` | 第6课：RMSNorm（一次归约，LLaMA/Qwen用）⭐ |
| `lesson6_layernorm.py` | 第6课：LayerNorm（两次归约，BERT用） |
| `lesson7_p1_problem.py` | 第7课：Attention 显存爆炸问题演示 |
| `lesson7_p2_online_softmax.py` | 第7课：Online Softmax 算法（纯NumPy验证）⭐ |
| `lesson7_p3_flash.py` | 第7课：FlashAttention kernel ⭐⭐⭐ |
| `lesson7_p3_memory.py` | 第7课：FlashAttention 显存节省验证 |
| `explain_block_input.py` | 图解：单个 Block 读取 A/B 哪些数据 |
| `triton_bandwidth.png` / `triton_fusion.png` | 性能图 |


---

## 十、下一步学习方向

### 已掌握 ✅
- GPU 并行思维 / Block 模型
- 5 大核心概念（jit/program_id/offsets/mask/load-store）
- 算子融合（减少显存访问）
- 归约操作（max/sum；一次归约 RMSNorm、两次归约 LayerNorm）
- 二维分块 + Tensor Core + autotune + 缓存优化
- Memory Bound vs Compute Bound 方法论
- 性能黄金判断法则（Triton 能否赢 PyTorch）
- **Online Softmax + FlashAttention（终极实战，省显存257倍）** ⭐

### 可继续 🚀
1. ~~Fused Attention（FlashAttention 简化版）~~ ✅ 已完成（第7课）
2. ~~LayerNorm / RMSNorm kernel~~ ✅ 已完成（第6课）
3. **FlashAttention 进阶** —— 因果掩码(causal mask)、反向传播、多头注意力(MHA)
4. **Dropout / GELU 等融合算子** —— 巩固融合
5. **性能分析工具** —— Nsight Compute、`triton.testing.perf_report` 画专业图
6. **更深的优化** —— Warp specialization、Persistent kernel、FP8、对标官方 flash-attn

### 权威资源
- Triton 官方教程：https://triton-lang.org/main/getting-started/tutorials/
- Triton GitHub：https://github.com/triton-lang/triton
- GPU MODE（原 CUDA MODE）Lecture 14：Practitioners Guide to Triton
- FlashAttention 论文 + 官方 Triton 实现

### 核心方法论（永远适用）
```
1. 先分类：Memory Bound or Compute Bound？
2. 知天花板：带宽极限 or 算力极限？
3. 选武器：融合 / 分块 / 缓存优化 / autotune
4. 必测量：do_bench，别凭感觉
5. 看相对：相对误差、利用率%
```

---

*笔记整理完成。建议配合各 lessonX.py 代码边读边跑，效果最佳。Happy Triton Hacking! 🚀*
