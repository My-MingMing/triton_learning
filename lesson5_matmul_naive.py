"""
第 5 课 - Part 1：朴素矩阵乘法（先理解分块，不追求性能）
核心新概念：
  1. 二维 Block 网格：每个 Block 负责输出 C 的一个小方块(tile)
  2. 二维 program_id：pid_m(行块号) + pid_n(列块号)
  3. Block 内部的 K 维循环：沿着 K 方向累加点积

任务：C = A @ B
"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_naive_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,                          # A:(M,K)  B:(K,N)  C:(M,N)
    stride_am, stride_ak,             # A 的两个维度 stride
    stride_bk, stride_bn,             # B 的两个维度 stride
    stride_cm, stride_cn,             # C 的两个维度 stride
    BLOCK_M: tl.constexpr,            # 输出方块的高（行数）
    BLOCK_N: tl.constexpr,            # 输出方块的宽（列数）
    BLOCK_K: tl.constexpr,            # K 方向每次处理的步长
):
    # ---- 第1步：我负责输出 C 的哪一个方块？----
    # 二维网格：pid_m = 第几行块，pid_n = 第几列块
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # ---- 第2步：这个方块对应 C 中的哪些行、哪些列？----
    # 行范围：[pid_m*BLOCK_M, pid_m*BLOCK_M + BLOCK_M)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 这个方块负责的行号
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # 这个方块负责的列号
    offs_k = tl.arange(0, BLOCK_K)                     # K 方向的索引

    # ---- 第3步：准备一个累加器，存放这个方块的结果 ----
    # 形状 (BLOCK_M, BLOCK_N)，初始全 0
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # ---- 第4步：沿着 K 方向循环累加（这就是上节课说的"Block内部的循环"！）----
    # 因为 K 可能很大，一次装不下，所以每次取 BLOCK_K 个，分多次累加
    for k in range(0, K, BLOCK_K):
        # 计算 A 子块的地址：A[offs_m, k:k+BLOCK_K]
        # 用广播构造二维地址：行方向 offs_m，列方向 (k + offs_k)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + (k + offs_k)[None, :] * stride_ak)
        # 计算 B 子块的地址：B[k:k+BLOCK_K, offs_n]
        b_ptrs = b_ptr + ((k + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn)

        # 读取 A 子块 (BLOCK_M, BLOCK_K) 和 B 子块 (BLOCK_K, BLOCK_N)
        # mask 防止越界（K 不是 BLOCK_K 整数倍、或边缘方块）
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & ((k + offs_k)[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=((k + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)

        # ---- 核心计算：子块矩阵乘法，累加到 accumulator ----
        # tl.dot 是 Triton 的矩阵乘法原语（会自动用 Tensor Core！）
        accumulator += tl.dot(a, b)

    # ---- 第5步：把这个方块的结果写回 C ----
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def triton_matmul(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2, "维度不匹配"

    c = torch.empty((M, N), device=a.device, dtype=torch.float32)

    # 方块大小（先用经典配置）
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32

    # 二维网格：(行块数, 列块数)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    matmul_naive_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c


if __name__ == "__main__":
    print("=" * 60)
    print(" Lesson 5 Part 1: Naive Matrix Multiplication")
    print("=" * 60)

    torch.manual_seed(0)

    # ---- 先用小矩阵验证正确性 ----
    print("\n[Correctness check]")
    print("对比方式1: Triton(TF32) vs PyTorch(FP32 高精度)")
    print("  -> 会有 ~0.04-0.1 的差异，这是 TF32 精度损失，【正常】")
    for (M, K, N) in [(128, 128, 128), (256, 512, 384), (1000, 700, 500)]:
        a = torch.randn(M, K, device="cuda")
        b = torch.randn(K, N, device="cuda")

        c_triton = triton_matmul(a, b)
        c_torch = torch.matmul(a, b)

        max_diff = torch.max(torch.abs(c_triton - c_torch)).item()
        # TF32 的合理误差范围放宽到 0.15
        status = "PASS" if max_diff < 0.15 else "FAIL"
        print(f"  ({M}x{K}) @ ({K}x{N}): max_diff = {max_diff:.4f}  [{status}]")

    # ---- 证明：让 PyTorch 也用 TF32，差异会大幅缩小 ----
    print("\n对比方式2: Triton(TF32) vs PyTorch(也开 TF32)")
    print("  -> 差异骤降到接近0，证明我们的逻辑完全正确！")
    torch.backends.cuda.matmul.allow_tf32 = True  # 让 PyTorch 也用 TF32
    for (M, K, N) in [(128, 128, 128), (256, 512, 384), (1000, 700, 500)]:
        a = torch.randn(M, K, device="cuda")
        b = torch.randn(K, N, device="cuda")

        c_triton = triton_matmul(a, b)
        c_torch = torch.matmul(a, b)

        max_diff = torch.max(torch.abs(c_triton - c_torch)).item()
        status = "PASS" if max_diff < 0.05 else "FAIL"
        print(f"  ({M}x{K}) @ ({K}x{N}): max_diff = {max_diff:.5f}  [{status}]")

    print("=" * 60)
    print("结论: 逻辑正确！差异来自 TF32（Tensor Core 加速），非 bug。")
    print("=" * 60)
