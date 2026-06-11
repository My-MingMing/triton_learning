"""
第 3 课：算子融合 (Kernel Fusion)
目标：见证 Triton 通过"融合"碾压 PyTorch

任务：计算 output = relu((a + b) * c)
  - PyTorch 版：3 个独立 kernel，中间结果反复进出显存（8N 次访问）
  - Triton 版：1 个融合 kernel，中间结果不落地（4N 次访问）
"""
import torch
import triton
import triton.language as tl


# ============================================================
# Triton 融合 kernel：一次性完成 (a+b)*c 再 relu
# ============================================================
@triton.jit
def fused_kernel(a_ptr, b_ptr, c_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # 一次性把 a、b、c 读进来
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)

    # ---- 关键：所有中间计算都在 GPU 寄存器里完成，不写回显存！----
    tmp = (a + b) * c              # 中间结果 tmp 不落地
    out = tl.where(tmp > 0, tmp, 0.0)  # relu：大于0保留，否则置0

    # 只把最终结果写回显存
    tl.store(out_ptr + offsets, out, mask=mask)


def triton_fused(a, b, c):
    out = torch.empty_like(a)
    n = a.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    fused_kernel[grid](a, b, c, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


# ============================================================
# PyTorch 版：自然写法（背后是 3 个独立 kernel）
# ============================================================
def torch_unfused(a, b, c):
    return torch.relu((a + b) * c)


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print(" Kernel Fusion: output = relu((a + b) * c)")
    print(" Triton (1 fused kernel) vs PyTorch (3 separate kernels)")
    print("=" * 70)

    # 先验证结果正确性
    torch.manual_seed(0)
    a = torch.randn(2**24, device="cuda")
    b = torch.randn(2**24, device="cuda")
    c = torch.randn(2**24, device="cuda")

    out_triton = triton_fused(a, b, c)
    out_torch = torch_unfused(a, b, c)
    max_diff = torch.max(torch.abs(out_triton - out_torch)).item()
    print(f"\n[Correctness] max diff = {max_diff}  ", end="")
    print("(PASS)" if max_diff < 1e-5 else "(FAIL!)")

    # 性能对比
    print("\n" + "-" * 70)
    print(f"{'Size':>12} | {'Triton(ms)':>11} | {'PyTorch(ms)':>11} | "
          f"{'Speedup':>8} | {'Triton GB/s':>11} | {'Torch GB/s':>11}")
    print("-" * 70)

    for size in [2**20, 2**22, 2**24, 2**26, 2**28]:
        a = torch.randn(size, device="cuda")
        b = torch.randn(size, device="cuda")
        c = torch.randn(size, device="cuda")

        ms_t = triton.testing.do_bench(lambda: triton_fused(a, b, c))
        ms_p = triton.testing.do_bench(lambda: torch_unfused(a, b, c))

        speedup = ms_p / ms_t  # PyTorch 耗时 / Triton 耗时 = 加速倍数

        # 带宽：Triton 实际访问 4N，PyTorch 实际访问 8N（都按各自真实访问量算）
        bw_t = size * 4 * 4 / (ms_t / 1e3) / 1e9   # 4N 次 x 4字节
        bw_p = size * 8 * 4 / (ms_p / 1e3) / 1e9   # 8N 次 x 4字节

        size_str = f"{size // 2**20}M"
        print(f"{size_str:>12} | {ms_t:>11.4f} | {ms_p:>11.4f} | "
              f"{speedup:>7.2f}x | {bw_t:>11.1f} | {bw_p:>11.1f}")

    print("=" * 70)
    print("Speedup > 1 means Triton is faster. Expect ~1.5-2x due to fewer memory accesses.")
    print("=" * 70)
