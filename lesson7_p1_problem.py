"""
第 7 课 Part 1：直观感受标准 Attention 的"显存爆炸"问题
看 S = Q@K^T 这个 (N,N) 中间矩阵随序列长度暴涨
"""
import sys
import io
# 强制标准输出用 UTF-8，避免 Windows GBK 终端报错
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import torch

print("=" * 65)
print(" 标准 Attention 的中间矩阵 S = Q@K^T 有多大？")
print("=" * 65)
print(f"{'序列长度 N':>12} | {'S矩阵元素数':>16} | {'S占显存(float32)':>18}")
print("-" * 65)

for N in [512, 2048, 8192, 16384, 32768]:
    elements = N * N
    mem_mb = elements * 4 / 1e6   # float32 = 4字节
    if mem_mb >= 1000:
        mem_str = f"{mem_mb/1000:.2f} GB"
    else:
        mem_str = f"{mem_mb:.1f} MB"
    print(f"{N:>12} | {elements:>16,} | {mem_str:>18}")

print("=" * 65)
print("结论：S 矩阵随 N² 增长！长序列时显存直接爆炸。")
print("FlashAttention 的目标：永远不把完整的 S 矩阵写到显存里！")
print("=" * 65)

# 实际演示一下：标准 attention 的显存占用
print("\n[实测] 标准 attention vs 序列长度的显存占用：")
print("-" * 65)

def standard_attention(Q, K, V):
    """标准实现：显式构造 S 矩阵"""
    d = Q.shape[-1]
    S = (Q @ K.transpose(-2, -1)) / (d ** 0.5)   # (N,N) 大矩阵！
    P = torch.softmax(S, dim=-1)
    O = P @ V
    return O

d = 64
for N in [1024, 2048, 4096]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    Q = torch.randn(N, d, device="cuda")
    K = torch.randn(N, d, device="cuda")
    V = torch.randn(N, d, device="cuda")

    O = standard_attention(Q, K, V)
    torch.cuda.synchronize()

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    # 输入数据本身的大小
    input_mb = 3 * N * d * 4 / 1e6
    print(f"  N={N:>5}, d={d}: 峰值显存 {peak_mb:>7.1f} MB "
          f"(输入仅 {input_mb:.1f} MB，其余主要是 S 矩阵)")

print("-" * 65)
print("可见：峰值显存远超输入大小，多出来的就是那个 (N,N) 的 S 矩阵！")
print("=" * 65)
