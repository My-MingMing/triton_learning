"""
第 6 课 - Part 1：RMSNorm（现代大模型标配，如 LLaMA/Qwen）
巩固：行级归约（这次是"求均方"，一次归约）

公式：y_i = (x_i / sqrt(mean(x²) + eps)) * gamma_i
  - 一个 Block 处理一行（和 Softmax 同款结构）
  - 一次归约：把一行的 x² 求和
"""
import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(
    out_ptr,          # 输出矩阵
    x_ptr,            # 输入矩阵
    gamma_ptr,        # 可学习权重 gamma（长度 = 列数）
    x_row_stride,     # 输入每行 stride
    out_row_stride,   # 输出每行 stride
    n_cols,           # 列数
    eps,              # 防除零的小常数
    BLOCK_SIZE: tl.constexpr,
):
    # ---- 第1步：我负责第几行 ----
    row_idx = tl.program_id(0)

    # ---- 第2步：读这一行 ----
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    # 屏蔽位填 0（因为要算 x²，填0不影响平方和）
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # ---- 第3步：归约求均方（核心！一次归约）----
    x_squared = x * x                          # 逐元素平方
    mean_square = tl.sum(x_squared, axis=0) / n_cols   # 归约求和 / 列数 = 均方
    # 注意：分母用真实列数 n_cols（不是 BLOCK_SIZE），因为屏蔽位是0不算

    # ---- 第4步：算缩放系数 rms ----
    rms = tl.sqrt(mean_square + eps)

    # ---- 第5步：归一化 + 乘 gamma ----
    gamma = tl.load(gamma_ptr + col_offsets, mask=mask, other=0.0)
    y = (x / rms) * gamma

    # ---- 第6步：写回 ----
    out_ptrs = out_ptr + row_idx * out_row_stride + col_offsets
    tl.store(out_ptrs, y, mask=mask)


def triton_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6):
    """对 x 每行做 RMSNorm。x:(rows, cols)  gamma:(cols,)"""
    rows, cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(cols)
    rmsnorm_kernel[(rows,)](
        out, x, gamma,
        x.stride(0), out.stride(0),
        cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


# ---- PyTorch 参考实现（标准答案）----
def torch_rmsnorm(x, gamma, eps=1e-6):
    ms = x.pow(2).mean(dim=1, keepdim=True)   # 每行均方
    return x / torch.sqrt(ms + eps) * gamma


if __name__ == "__main__":
    print("=" * 60)
    print(" Lesson 6 Part 1: RMSNorm (used in LLaMA/Qwen)")
    print("=" * 60)

    torch.manual_seed(0)

    # ---- 小矩阵演示 ----
    print("\n[Demo] 3x4 matrix:")
    x = torch.randn(3, 4, device="cuda")
    gamma = torch.ones(4, device="cuda")   # 先用全1的gamma（相当于不缩放）
    print("Input:\n", x.cpu().numpy())

    out_triton = triton_rmsnorm(x, gamma)
    out_torch = torch_rmsnorm(x, gamma)
    print("\nTriton RMSNorm:\n", out_triton.cpu().numpy())
    print("\nPyTorch RMSNorm:\n", out_torch.cpu().numpy())

    # 验证：每行归一化后，均方应该接近1（当gamma=1时）
    rms_after = out_triton.pow(2).mean(dim=1).cpu().numpy()
    print("\n每行归一化后的均方(应接近1):", rms_after)

    # ---- 正确性 ----
    max_diff = torch.max(torch.abs(out_triton - out_torch)).item()
    print(f"\n[Correctness] max diff = {max_diff:.2e}  ",
          "(PASS)" if max_diff < 1e-4 else "(FAIL)")

    # ---- 性能对比 ----
    print("\n" + "-" * 60)
    print(f"{'Shape':>16} | {'Triton(ms)':>11} | {'PyTorch(ms)':>11} | {'Speedup':>8}")
    print("-" * 60)
    for rows, cols in [(4096, 1024), (8192, 2048), (16384, 4096), (8192, 8192)]:
        x = torch.randn(rows, cols, device="cuda")
        gamma = torch.randn(cols, device="cuda")
        ms_t = triton.testing.do_bench(lambda: triton_rmsnorm(x, gamma))
        ms_p = triton.testing.do_bench(lambda: torch_rmsnorm(x, gamma))
        print(f"{f'{rows}x{cols}':>16} | {ms_t:>11.4f} | {ms_p:>11.4f} | {ms_p/ms_t:>7.2f}x")
    print("=" * 60)
