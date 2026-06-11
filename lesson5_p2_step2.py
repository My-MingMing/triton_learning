"""
第 5 课 Part 2 - Step 2：公平对比（双方都用 TF32）
让 PyTorch 也开启 TF32，看 cuBLAS 的真实实力
"""
import torch
import triton
import triton.language as tl
import sys
sys.path.insert(0, r"C:\Users\Public\triton_learning")
from lesson5_matmul_naive import triton_matmul as naive_matmul

# 关键：让 PyTorch 也用 TF32（公平对比 Tensor Core 实力）
torch.backends.cuda.matmul.allow_tf32 = True


def tflops(ms, M, N, K):
    return 2 * M * N * K / (ms / 1e3) / 1e12


if __name__ == "__main__":
    print("=" * 72)
    print(" FAIR comparison: BOTH use TF32 (Tensor Core)")
    print(" Naive Triton vs PyTorch(cuBLAS with TF32)")
    print("=" * 72)
    print(f"{'Shape (M=N=K)':>14} | {'Naive(ms)':>10} | {'Torch(ms)':>10} | "
          f"{'Naive TFLOPS':>12} | {'Torch TFLOPS':>12} | {'Naive/Torch':>11}")
    print("-" * 72)

    for size in [512, 1024, 2048, 4096, 8192]:
        M = N = K = size
        a = torch.randn(M, K, device="cuda")
        b = torch.randn(K, N, device="cuda")

        ms_naive = triton.testing.do_bench(lambda: naive_matmul(a, b))
        ms_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))

        tf_naive = tflops(ms_naive, M, N, K)
        tf_torch = tflops(ms_torch, M, N, K)
        ratio = tf_naive / tf_torch * 100   # 我们达到 cuBLAS 的百分之多少

        print(f"{size:>14} | {ms_naive:>10.3f} | {ms_torch:>10.3f} | "
              f"{tf_naive:>12.1f} | {tf_torch:>12.1f} | {ratio:>9.0f}%")

    print("=" * 72)
    print("Naive/Torch = 我们的朴素版达到 cuBLAS 的百分之多少（越接近100%越好）")
    print("=" * 72)
