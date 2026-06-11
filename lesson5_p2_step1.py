"""
第 5 课 Part 2 - Step 1：朴素版 vs PyTorch(cuBLAS) 性能差距
指标：TFLOPS (每秒万亿次浮点运算)，衡量算力利用率
矩阵乘法 FLOPs = 2 * M * N * K （每个输出元素 K 次乘 + K 次加）
"""
import torch
import triton
import triton.language as tl
import sys
sys.path.insert(0, r"C:\Users\Public\triton_learning")
from lesson5_matmul_naive import triton_matmul as naive_matmul


def tflops(ms, M, N, K):
    """根据耗时算 TFLOPS"""
    flops = 2 * M * N * K          # 总浮点运算次数
    return flops / (ms / 1e3) / 1e12   # 转成 TFLOPS


if __name__ == "__main__":
    print("=" * 72)
    print(" Naive Triton vs PyTorch(cuBLAS)  -- Matrix Multiplication")
    print(" GPU: RTX 4090 (theoretical ~82 TFLOPS FP32)")
    print("=" * 72)
    print(f"{'Shape (M=N=K)':>14} | {'Naive(ms)':>10} | {'Torch(ms)':>10} | "
          f"{'Naive TFLOPS':>12} | {'Torch TFLOPS':>12} | {'Gap':>6}")
    print("-" * 72)

    # 用方阵测试，逐渐增大
    for size in [512, 1024, 2048, 4096]:
        M = N = K = size
        a = torch.randn(M, K, device="cuda")
        b = torch.randn(K, N, device="cuda")

        ms_naive = triton.testing.do_bench(lambda: naive_matmul(a, b))
        ms_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))

        tf_naive = tflops(ms_naive, M, N, K)
        tf_torch = tflops(ms_torch, M, N, K)
        gap = tf_torch / tf_naive   # PyTorch 比我们快几倍

        print(f"{size:>14} | {ms_naive:>10.3f} | {ms_torch:>10.3f} | "
              f"{tf_naive:>12.1f} | {tf_torch:>12.1f} | {gap:>5.1f}x")

    print("=" * 72)
    print("Gap = PyTorch 比朴素版快几倍。差距越大，说明优化空间越大。")
    print("=" * 72)
