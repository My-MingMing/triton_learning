"""
第 2 课：性能实测 —— Triton vs PyTorch 向量加法
核心目标：
  1. 学会用 triton.testing.do_bench 测 kernel 速度
  2. 理解 "内存带宽 (GB/s)" 这个性能指标
  3. 亲眼看到 "内存墙"：向量加法是 Memory Bound 的
"""
import torch
import triton
import triton.language as tl


# ---- 复用第 1 课的 kernel ----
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


def benchmark_one(size):
    """测试某个数据规模下，Triton 和 PyTorch 的速度 + 内存带宽"""
    a = torch.rand(size, device="cuda", dtype=torch.float32)
    b = torch.rand(size, device="cuda", dtype=torch.float32)

    # do_bench：Triton 官方测速工具
    # 它会自动多次运行、取中位数、剔除预热误差，比手动计时准确得多
    ms_triton = triton.testing.do_bench(lambda: triton_add(a, b))
    ms_torch = triton.testing.do_bench(lambda: a + b)

    # 计算【有效内存带宽】GB/s：
    #   每个元素涉及 3 次显存访问（读a、读b、写c），每个 float32 = 4 字节
    #   总字节数 = size * 3 * 4
    #   带宽 = 总字节数 / 时间   （时间单位 ms 转 s，字节转 GB）
    def bandwidth(ms):
        total_bytes = size * 3 * 4          # 3 次访问 x 4 字节
        gb = total_bytes / 1e9              # 转 GB
        s = ms / 1e3                        # ms 转 s
        return gb / s                       # GB/s

    return ms_triton, ms_torch, bandwidth(ms_triton), bandwidth(ms_torch)


if __name__ == "__main__":
    print("=" * 70)
    print(" Vector Add: Triton vs PyTorch  (GPU: RTX 4090)")
    print("=" * 70)
    print(f"{'Size':>12} | {'Triton(ms)':>11} | {'PyTorch(ms)':>11} | "
          f"{'Triton GB/s':>11} | {'Torch GB/s':>11}")
    print("-" * 70)

    # 测试不同数据规模（从小到大）
    sizes = [
        2**12,    # 4 K
        2**16,    # 64 K
        2**20,    # 1 M
        2**24,    # 16 M
        2**26,    # 64 M
        2**28,    # 256 M
    ]

    for size in sizes:
        mt, mp, bt, bp = benchmark_one(size)
        # 格式化数据规模显示
        if size >= 2**20:
            size_str = f"{size // 2**20}M"
        elif size >= 2**10:
            size_str = f"{size // 2**10}K"
        else:
            size_str = str(size)
        print(f"{size_str:>12} | {mt:>11.4f} | {mp:>11.4f} | "
              f"{bt:>11.1f} | {bp:>11.1f}")

    print("=" * 70)
    print("RTX 4090 spec memory bandwidth: ~1008 GB/s (theoretical max)")
    print("=" * 70)
