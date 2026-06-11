"""
第 4 课：Softmax —— 二维数据 + 归约 (Reduction)
核心新概念：
  1. 一个 Block 处理一整行（Block 数 = 行数）
  2. 归约操作：tl.max(求行最大值) / tl.sum(求行总和)
  3. 数值稳定：safe softmax（先减去最大值，防止 exp 溢出）

任务：对矩阵的每一行做 softmax
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    out_ptr,            # 输出矩阵地址
    in_ptr,             # 输入矩阵地址
    in_row_stride,      # 输入矩阵：每行之间隔多少个元素（用于定位行）
    out_row_stride,     # 输出矩阵：每行的 stride
    n_cols,             # 矩阵列数（即每行有多少个元素）
    BLOCK_SIZE: tl.constexpr,  # Block 大小（要 >= n_cols，一个 Block 装下一整行）
):
    # ---- 第1步：我负责第几行？----
    # 这次 program_id 代表【行号】，因为我们让每个 Block 处理一整行
    row_idx = tl.program_id(axis=0)

    # ---- 第2步：定位到我这一行的起始地址 ----
    # 第 row_idx 行的起始位置 = 基地址 + row_idx * 每行的stride
    row_start_ptr = in_ptr + row_idx * in_row_stride

    # ---- 第3步：读取我这一整行 ----
    # 一行有 n_cols 个元素，我们用 BLOCK_SIZE 个"槽位"去装
    col_offsets = tl.arange(0, BLOCK_SIZE)
    in_ptrs = row_start_ptr + col_offsets
    # mask：因为 BLOCK_SIZE 可能 > n_cols，多出的槽位要屏蔽
    # 屏蔽位置填 -inf，这样它们在求 max 时不会被选中、求 exp 时 = 0
    mask = col_offsets < n_cols
    row = tl.load(in_ptrs, mask=mask, other=-float("inf"))

    # ---- 第4步：归约求最大值（第1次归约！）----
    # tl.max 把一整行的多个数 → 汇总成 1 个最大值
    row_max = tl.max(row, axis=0)

    # ---- 第5步：减去最大值，再求 exp（safe softmax 防溢出）----
    row_minus_max = row - row_max
    numerator = tl.exp(row_minus_max)   # 分子：exp(xi - max)

    # ---- 第6步：归约求总和（第2次归约！）----
    # tl.sum 把所有 exp 值 → 汇总成 1 个总和（即分母）
    denominator = tl.sum(numerator, axis=0)

    # ---- 第7步：相除得到 softmax 结果 ----
    softmax_output = numerator / denominator

    # ---- 第8步：写回输出 ----
    out_row_start_ptr = out_ptr + row_idx * out_row_stride
    out_ptrs = out_row_start_ptr + col_offsets
    tl.store(out_ptrs, softmax_output, mask=mask)


def triton_softmax(x: torch.Tensor):
    """对 x 的每一行做 softmax。x 形状 = (n_rows, n_cols)"""
    n_rows, n_cols = x.shape

    # BLOCK_SIZE 必须 >= n_cols（一个 Block 要能装下一整行）
    # 取大于等于 n_cols 的最小 2 的幂
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    out = torch.empty_like(x)

    # 关键：grid = (行数,)  → 启动 n_rows 个 Block，每个处理一行
    grid = (n_rows,)
    softmax_kernel[grid](
        out, x,
        x.stride(0),      # 输入每行的 stride（行与行间隔多少元素）
        out.stride(0),    # 输出每行的 stride
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


if __name__ == "__main__":
    print("=" * 60)
    print(" Lesson 4: Softmax (2D data + reduction)")
    print("=" * 60)

    # ---- 用一个小矩阵直观演示 ----
    print("\n[Demo] A small 3x4 matrix:")
    torch.manual_seed(0)
    x_small = torch.randn(3, 4, device="cuda")
    print("Input:\n", x_small.cpu().numpy())

    out_triton = triton_softmax(x_small)
    out_torch = torch.softmax(x_small, dim=1)  # PyTorch 对每行(dim=1)做softmax

    print("\nTriton softmax:\n", out_triton.cpu().numpy())
    print("\nPyTorch softmax:\n", out_torch.cpu().numpy())
    print("\nEach row sums to 1? Triton row sums:",
          out_triton.sum(dim=1).cpu().numpy())

    # ---- 正确性验证 ----
    max_diff = torch.max(torch.abs(out_triton - out_torch)).item()
    print(f"\n[Correctness] max diff vs PyTorch = {max_diff:.2e}  ", end="")
    print("(PASS)" if max_diff < 1e-5 else "(FAIL!)")

    # ---- 性能对比（用大矩阵）----
    print("\n" + "-" * 60)
    print(f"{'Shape':>16} | {'Triton(ms)':>11} | {'PyTorch(ms)':>11} | {'Speedup':>8}")
    print("-" * 60)
    for n_rows, n_cols in [(1823, 256), (1823, 1024), (4096, 2048), (8192, 4096)]:
        x = torch.randn(n_rows, n_cols, device="cuda")
        ms_t = triton.testing.do_bench(lambda: triton_softmax(x))
        ms_p = triton.testing.do_bench(lambda: torch.softmax(x, dim=1))
        shape_str = f"{n_rows}x{n_cols}"
        print(f"{shape_str:>16} | {ms_t:>11.4f} | {ms_p:>11.4f} | {ms_p/ms_t:>7.2f}x")
    print("=" * 60)
