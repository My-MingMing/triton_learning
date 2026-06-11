"""
第 6 课 - Part 2：LayerNorm（传统 Transformer 用，如 BERT）
巩固：两次归约（① 求均值  ② 求方差）

公式：y = (x - mean) / sqrt(var + eps) * gamma + beta
  - 第1次归约：mean = sum(x) / n
  - 第2次归约：var = sum((x - mean)²) / n
对比 RMSNorm：多了"减均值"和"加beta"，多一次归约
"""
import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_kernel(
    out_ptr, x_ptr, gamma_ptr, beta_ptr,
    x_row_stride, out_row_stride,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # 读这一行
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # ---- 第1次归约：求均值 ----
    mean = tl.sum(x, axis=0) / n_cols

    # ---- 第2次归约：求方差 ----
    # var = mean((x - mean)²)
    x_centered = tl.where(mask, x - mean, 0.0)   # 减均值（屏蔽位强制置0，避免-mean污染）
    var = tl.sum(x_centered * x_centered, axis=0) / n_cols

    # ---- 归一化 ----
    rstd = 1.0 / tl.sqrt(var + eps)              # 1/标准差
    x_norm = x_centered * rstd

    # ---- 仿射变换：* gamma + beta ----
    gamma = tl.load(gamma_ptr + col_offsets, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + col_offsets, mask=mask, other=0.0)
    y = x_norm * gamma + beta

    # 写回
    out_ptrs = out_ptr + row_idx * out_row_stride + col_offsets
    tl.store(out_ptrs, y, mask=mask)


def triton_layernorm(x, gamma, beta, eps=1e-5):
    rows, cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(cols)
    layernorm_kernel[(rows,)](
        out, x, gamma, beta,
        x.stride(0), out.stride(0),
        cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


if __name__ == "__main__":
    print("=" * 60)
    print(" Lesson 6 Part 2: LayerNorm (two reductions: mean + var)")
    print("=" * 60)

    torch.manual_seed(0)

    # ---- 小矩阵演示 ----
    print("\n[Demo] 3x4 matrix:")
    x = torch.randn(3, 4, device="cuda")
    gamma = torch.ones(4, device="cuda")
    beta = torch.zeros(4, device="cuda")

    out_triton = triton_layernorm(x, gamma, beta)
    # PyTorch 内置 layer_norm 作为标准答案
    out_torch = torch.nn.functional.layer_norm(x, (4,), gamma, beta, eps=1e-5)

    print("Triton LayerNorm:\n", out_triton.cpu().numpy())
    print("\nPyTorch LayerNorm:\n", out_torch.cpu().numpy())

    # 验证：归一化后每行均值≈0，方差≈1
    print("\n每行均值(应接近0):", out_triton.mean(dim=1).cpu().numpy())
    print("每行方差(应接近1):", out_triton.var(dim=1, unbiased=False).cpu().numpy())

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
        beta = torch.randn(cols, device="cuda")
        ms_t = triton.testing.do_bench(lambda: triton_layernorm(x, gamma, beta))
        ms_p = triton.testing.do_bench(
            lambda: torch.nn.functional.layer_norm(x, (cols,), gamma, beta))
        print(f"{f'{rows}x{cols}':>16} | {ms_t:>11.4f} | {ms_p:>11.4f} | {ms_p/ms_t:>7.2f}x")
    print("=" * 60)
    print("注：PyTorch 的 layer_norm 是高度优化的融合 kernel，所以这次较难大幅超越")
    print("=" * 60)
