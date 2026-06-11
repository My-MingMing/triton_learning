"""
第 7 课 Part 3 补充：验证 FlashAttention 的显存节省
对比标准 Attention（存完整S矩阵）vs FlashAttention（不存S）的峰值显存
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import torch
import triton
sys.path.insert(0, r"C:\Users\Public\triton_learning")
from lesson7_p3_flash import flash_attention, standard_attention


def measure_memory(func, Q, K, V):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    O = func(Q, K, V)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (peak - base) / 1e6   # 额外峰值显存 MB


print("=" * 72)
print(" FlashAttention 显存节省验证")
print("=" * 72)
print(f"{'序列长度N':>10} | {'标准Attn峰值':>14} | {'Flash峰值':>12} | {'节省倍数':>10}")
print("-" * 72)

d = 64
for N in [1024, 2048, 4096, 8192]:
    Q = torch.randn(N, d, device="cuda")
    K = torch.randn(N, d, device="cuda")
    V = torch.randn(N, d, device="cuda")

    mem_std = measure_memory(standard_attention, Q, K, V)
    mem_flash = measure_memory(flash_attention, Q, K, V)
    ratio = mem_std / mem_flash if mem_flash > 0 else float('inf')

    print(f"{N:>10} | {mem_std:>11.1f} MB | {mem_flash:>9.1f} MB | {ratio:>9.1f}x")

print("=" * 72)
print("标准 Attn 的显存随 N² 增长（存S矩阵）；Flash 只随 N 增长（不存S）")
print("=> 序列越长，FlashAttention 省显存越多！这就是它能处理长文本的原因")
print("=" * 72)

# 性能对比
print("\n[性能对比] FlashAttention vs 标准 Attention 耗时：")
print("-" * 72)
print(f"{'序列长度N':>10} | {'标准(ms)':>10} | {'Flash(ms)':>10} | {'加速':>8}")
print("-" * 72)
for N in [1024, 2048, 4096]:
    Q = torch.randn(N, d, device="cuda")
    K = torch.randn(N, d, device="cuda")
    V = torch.randn(N, d, device="cuda")
    ms_std = triton.testing.do_bench(lambda: standard_attention(Q, K, V))
    ms_flash = triton.testing.do_bench(lambda: flash_attention(Q, K, V))
    print(f"{N:>10} | {ms_std:>10.4f} | {ms_flash:>10.4f} | {ms_std/ms_flash:>7.2f}x")
print("=" * 72)
print("注：这是教学版Flash(BLOCK=32较小)，主要演示显存节省。")
print("    生产级Flash(如官方实现)经过深度优化，速度也会大幅领先。")
print("=" * 72)
