"""
第 1 课：向量加法 (Vector Addition)
目标：理解 Triton 最核心的 5 个概念
  1. @triton.jit        —— 标记 GPU kernel
  2. tl.program_id      —— "我是第几个 Block"
  3. offsets            —— "我负责哪些数据"
  4. mask               —— "防止越界"
  5. tl.load / tl.store —— "读显存 / 写显存"
"""
import torch
import triton
import triton.language as tl


# ============================================================
# 【核心部分】这是运行在 GPU 上的 kernel 函数
# ============================================================
@triton.jit  # ← 这个装饰器告诉 Triton：把下面的函数编译成 GPU 代码
def add_kernel(
    a_ptr,            # 输入数组 a 的【显存地址】(指针)
    b_ptr,            # 输入数组 b 的【显存地址】(指针)
    c_ptr,            # 输出数组 c 的【显存地址】(指针)
    n_elements,       # 数组总长度
    BLOCK_SIZE: tl.constexpr,  # 每个 Block 处理多少个元素(编译期常量)
):
    # ---- 第 1 步：我是第几个 Block？----
    # 假设数据被切成了很多块，pid 就是当前这个块的编号 (0, 1, 2, ...)
    pid = tl.program_id(axis=0)

    # ---- 第 2 步：我这个 Block 负责哪些数据？----
    # 比如 BLOCK_SIZE=4：
    #   第 0 块负责 [0,1,2,3]
    #   第 1 块负责 [4,5,6,7]
    #   第 2 块负责 [8,9,10,11] ...
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)  # arange 生成 [0,1,2,...,BLOCK_SIZE-1]

    # ---- 第 3 步：防止越界 ----
    # 如果总长度不是 BLOCK_SIZE 的整数倍，最后一块可能会超出数组范围
    # mask 是一个布尔数组，标记哪些位置是【有效】的
    mask = offsets < n_elements

    # ---- 第 4 步：从显存读取数据 ----
    # mask=mask 的作用：越界的位置不读取（避免非法访问）
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)

    # ---- 第 5 步：计算（这一行就是核心运算）----
    c = a + b  # 注意：这里 a、b 是【一整块】数据，是并行相加的！

    # ---- 第 6 步：把结果写回显存 ----
    tl.store(c_ptr + offsets, c, mask=mask)


# ============================================================
# 【封装部分】一个好用的 Python 函数，内部调用上面的 kernel
# ============================================================
def vector_add(a: torch.Tensor, b: torch.Tensor):
    # 创建一个空的输出张量（和输入同样大小、同样在 GPU 上）
    c = torch.empty_like(a)
    n_elements = a.numel()  # 元素总数

    # 决定每个 Block 处理多少元素（必须是 2 的幂，这里先固定 1024）
    BLOCK_SIZE = 1024

    # 计算需要多少个 Block：
    #   比如 n=5000, BLOCK_SIZE=1024 → 需要 ceil(5000/1024)=5 个 Block
    #   triton.cdiv = ceiling division（向上取整除法）
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    # 启动 kernel！
    # add_kernel[grid](...) 这个语法 = "用 grid 这么多个 Block 来执行 kernel"
    add_kernel[grid](a, b, c, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return c


# ============================================================
# 【验证部分】对比 Triton 和 PyTorch 的结果是否一致
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("第 1 课：向量加法")
    print("=" * 55)

    # 准备数据：两个长度为 98432 的随机数组（故意取一个非整数倍的数，测试 mask）
    torch.manual_seed(0)
    size = 98432
    a = torch.rand(size, device="cuda")
    b = torch.rand(size, device="cuda")

    # 用我们自己写的 Triton kernel 计算
    c_triton = vector_add(a, b)

    # 用 PyTorch 内置的加法计算（作为"标准答案"）
    c_torch = a + b

    # 对比两者的最大差异
    max_diff = torch.max(torch.abs(c_triton - c_torch)).item()

    print(f"数组长度       : {size}")
    print(f"BLOCK_SIZE     : 1024")
    print(f"需要的 Block 数: {triton.cdiv(size, 1024)}")
    print("-" * 55)
    print(f"Triton 结果 [:5]: {c_triton[:5].tolist()}")
    print(f"PyTorch结果 [:5]: {c_torch[:5].tolist()}")
    print(f"两者最大差异    : {max_diff}")
    print("-" * 55)
    if max_diff == 0:
        print("[SUCCESS] 结果完全一致！你的第一个 kernel 成功了！")
    else:
        print(f"[CHECK] 差异 {max_diff}（浮点误差，可接受）")
    print("=" * 55)
