"""
第 2 课配套：画出 "带宽 vs 数据规模" 曲线图
直观展示：小数据带宽低（启动开销），大数据逼近硬件极限（内存墙）
"""
import torch
import triton
import triton.language as tl
import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接存文件
import matplotlib.pyplot as plt


@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, a + b, mask=mask)


def triton_add(a, b):
    c = torch.empty_like(a)
    n = a.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    add_kernel[grid](a, b, c, n, BLOCK_SIZE=BLOCK_SIZE)
    return c


sizes = [2**i for i in range(12, 29)]  # 4K 到 256M
triton_bw = []
torch_bw = []

print("Benchmarking... (画图用，稍等)")
for size in sizes:
    a = torch.rand(size, device="cuda", dtype=torch.float32)
    b = torch.rand(size, device="cuda", dtype=torch.float32)
    ms_t = triton.testing.do_bench(lambda: triton_add(a, b))
    ms_p = triton.testing.do_bench(lambda: a + b)
    gb = size * 3 * 4 / 1e9
    triton_bw.append(gb / (ms_t / 1e3))
    torch_bw.append(gb / (ms_p / 1e3))
    print(f"  size={size:>12}  triton={triton_bw[-1]:6.1f} GB/s  torch={torch_bw[-1]:6.1f} GB/s")

# 画图
plt.figure(figsize=(10, 6))
x = list(range(len(sizes)))
plt.plot(x, triton_bw, "o-", label="Triton", linewidth=2, markersize=7)
plt.plot(x, torch_bw, "s-", label="PyTorch", linewidth=2, markersize=7)
plt.axhline(y=1008, color="r", linestyle="--", linewidth=1.5,
            label="RTX 4090 theoretical max (~1008 GB/s)")

plt.xticks(x, [f"2^{i}" for i in range(12, 29)], rotation=45)
plt.xlabel("Vector Size (number of elements)", fontsize=12)
plt.ylabel("Memory Bandwidth (GB/s)", fontsize=12)
plt.title("Vector Add Performance: Triton vs PyTorch\n(Memory Bound -> both hit the bandwidth wall)",
          fontsize=13)
plt.legend(fontsize=11, loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()

out_path = r"C:\Users\Public\triton_learning\lesson2_bandwidth.png"
plt.savefig(out_path, dpi=120)
print(f"\n[OK] 图已保存到: {out_path}")
