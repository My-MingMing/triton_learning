"""
第 5 课 Part 2 - Step 3：优化版矩阵乘法
两大优化武器：
  1. Grouped Ordering（分组排序）：重排 Block 执行顺序，提高 L2 缓存命中
  2. @triton.autotune（自动调优）：自动尝试多种 BLOCK 配置，选最快的

对比：朴素版 vs 优化版 vs PyTorch(cuBLAS)
"""
import torch
import triton
import triton.language as tl
import sys
sys.path.insert(0, r"C:\Users\Public\triton_learning")
from lesson5_matmul_naive import triton_matmul as naive_matmul

torch.backends.cuda.matmul.allow_tf32 = True


# ============================================================
# @triton.autotune：让 Triton 自动尝试这些配置，选最快的！
# ============================================================
@triton.autotune(
    configs=[
        # 每个 Config 是一组候选参数，Triton 会全部跑一遍，记住最快的
        # 注意：配置要适配硬件的共享内存上限（4090 约 100KB/block）
        # 共享内存占用 ≈ (BLOCK_M + BLOCK_N) * BLOCK_K * 4字节 * num_stages
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_M': 8}, num_stages=2, num_warps=8),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64,  'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=2, num_warps=8),
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=2, num_warps=8),
    ],
    key=['M', 'N', 'K'],   # 当 M/N/K 变化时，重新调优
)
@triton.jit
def matmul_opt_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,   # 分组大小：每组包含多少个 行块
):
    # ---- 核心优化：Grouped Ordering（重排 Block 执行顺序）----
    pid = tl.program_id(axis=0)   # 这次用一维 pid，自己手动换算行列
    num_pid_m = tl.cdiv(M, BLOCK_M)   # 行方向总块数
    num_pid_n = tl.cdiv(N, BLOCK_N)   # 列方向总块数

    # 把线性的 pid 重新映射成 (pid_m, pid_n)，但按"分组"的方式排列
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group           # 我属于第几个 group
    first_pid_m = group_id * GROUP_M             # 这个 group 的起始行块
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)  # 处理边界
    # 在 group 内重新排列：让相邻 pid 落在同一小区域，提高缓存命中
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ---- 后面的计算逻辑和朴素版完全一样 ----
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def opt_matmul(a, b):
    M, K = a.shape
    K2, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    # 一维网格，总块数 = 行块数 * 列块数。Block 大小由 autotune 决定，所以用 lambda
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),)
    matmul_opt_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c


def tflops(ms, M, N, K):
    return 2 * M * N * K / (ms / 1e3) / 1e12


if __name__ == "__main__":
    print("=" * 78)
    print(" Optimized Matmul: Naive vs Optimized(grouped+autotune) vs cuBLAS")
    print("=" * 78)

    # 先验证优化版正确性
    torch.manual_seed(0)
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    c_opt = opt_matmul(a, b)
    c_ref = torch.matmul(a.double(), b.double()).float()
    rel_err = (torch.norm(c_opt - c_ref) / torch.norm(c_ref)).item()
    print(f"\n[Correctness] 优化版相对误差 = {rel_err:.6f}  ",
          "(PASS)" if rel_err < 5e-3 else "(FAIL)")
    print("(autotune 首次运行会自动尝试多种配置，稍等片刻...)\n")

    print(f"{'Shape':>8} | {'Naive':>9} | {'Opt':>9} | {'cuBLAS':>9} | "
          f"{'Opt vs cuBLAS':>13}")
    print(f"{'(M=N=K)':>8} | {'TFLOPS':>9} | {'TFLOPS':>9} | {'TFLOPS':>9} | {'(%)':>13}")
    print("-" * 78)

    for size in [1024, 2048, 4096, 8192]:
        M = N = K = size
        a = torch.randn(M, K, device="cuda")
        b = torch.randn(K, N, device="cuda")

        ms_naive = triton.testing.do_bench(lambda: naive_matmul(a, b))
        ms_opt = triton.testing.do_bench(lambda: opt_matmul(a, b))
        ms_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))

        tf_naive = tflops(ms_naive, M, N, K)
        tf_opt = tflops(ms_opt, M, N, K)
        tf_torch = tflops(ms_torch, M, N, K)
        pct = tf_opt / tf_torch * 100

        print(f"{size:>8} | {tf_naive:>9.1f} | {tf_opt:>9.1f} | {tf_torch:>9.1f} | "
              f"{pct:>12.0f}%")

    print("=" * 78)
    print("看大矩阵(8192)：优化版应该比朴素版大幅提升，接近 cuBLAS！")
    print("=" * 78)
