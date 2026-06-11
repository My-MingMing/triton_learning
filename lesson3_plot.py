"""
第 3 课配套图：可视化算子融合的威力
左图：显存访问量对比（理论）  右图：实际耗时对比（实测）
"""
import torch
import triton
import triton.language as tl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@triton.jit
def fused_kernel(a_ptr, b_ptr, c_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)
    tmp = (a + b) * c
    out = tl.where(tmp > 0, tmp, 0.0)
    tl.store(out_ptr + offsets, out, mask=mask)


def triton_fused(a, b, c):
    out = torch.empty_like(a)
    n = a.numel()
    grid = (triton.cdiv(n, 1024),)
    fused_kernel[grid](a, b, c, out, n, BLOCK_SIZE=1024)
    return out


def torch_unfused(a, b, c):
    return torch.relu((a + b) * c)


# 测多个规模的耗时
sizes = [2**20, 2**22, 2**24, 2**26, 2**28]
labels = [f"{s//2**20}M" for s in sizes]
triton_ms, torch_ms = [], []

print("Benchmarking for plot...")
for size in sizes:
    a = torch.randn(size, device="cuda")
    b = torch.randn(size, device="cuda")
    c = torch.randn(size, device="cuda")
    triton_ms.append(triton.testing.do_bench(lambda: triton_fused(a, b, c)))
    torch_ms.append(triton.testing.do_bench(lambda: torch_unfused(a, b, c)))
    print(f"  {size//2**20:>4}M: triton={triton_ms[-1]:.3f}ms  torch={torch_ms[-1]:.3f}ms")

# 画图：左右两个子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# === 左图：显存访问量（理论）===
methods = ["PyTorch\n(3 kernels)", "Triton\n(1 fused kernel)"]
accesses = [8, 4]  # 8N vs 4N
colors = ["#ff7f0e", "#1f77b4"]
bars = ax1.bar(methods, accesses, color=colors, width=0.5)
ax1.set_ylabel("Memory Accesses (in units of N)", fontsize=12)
ax1.set_title("Why Fusion Wins: Memory Traffic\n(intermediate results don't touch DRAM)",
              fontsize=12)
for bar, val in zip(bars, accesses):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.15, f"{val}N",
             ha="center", fontsize=14, fontweight="bold")
ax1.set_ylim(0, 9.5)
ax1.annotate("", xy=(1, 4), xytext=(0, 8),
             arrowprops=dict(arrowstyle="->", color="green", lw=2))
ax1.text(0.5, 6.3, "2x less\ntraffic", ha="center", color="green",
         fontsize=12, fontweight="bold")

# === 右图：实际耗时（实测）===
x = range(len(sizes))
w = 0.35
ax2.bar([i - w/2 for i in x], torch_ms, w, label="PyTorch (3 kernels)", color="#ff7f0e")
ax2.bar([i + w/2 for i in x], triton_ms, w, label="Triton (fused)", color="#1f77b4")
ax2.set_xticks(list(x))
ax2.set_xticklabels(labels)
ax2.set_xlabel("Vector Size", fontsize=12)
ax2.set_ylabel("Time (ms, lower is better)", fontsize=12)
ax2.set_title("Measured Time on RTX 4090\n(Triton ~2x faster on large data)", fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, axis="y", alpha=0.3)
# 标注加速比
for i in x:
    sp = torch_ms[i] / triton_ms[i]
    ax2.text(i, max(torch_ms[i], triton_ms[i]) * 1.02, f"{sp:.2f}x",
             ha="center", fontsize=10, color="green", fontweight="bold")

plt.tight_layout()
out_path = r"C:\Users\Public\triton_learning\lesson3_fusion.png"
plt.savefig(out_path, dpi=120)
print(f"\n[OK] saved: {out_path}")
