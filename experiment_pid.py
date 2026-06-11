"""
小实验：让每个 Block 打印自己的 pid
目的：亲眼看到"同一行代码"产生了多个不同的 pid
"""
import torch
import triton
import triton.language as tl


@triton.jit
def show_pid_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 关键：每个 Block 副本都会执行这一行，但拿到的 pid 不同
    pid = tl.program_id(axis=0)

    # Triton 提供了 device_print，可以在 GPU 里打印
    # 我们把每个 Block 的 pid 和它负责的起始位置打印出来
    block_start = pid * BLOCK_SIZE
    # 注意 device_print 的限制：
    #   1) 只支持英文(ASCII)   2) 一次 print 只能跟一个变量
    # 格式：print("前缀字符串", 单个变量)
    print("Block pid =", pid)

    # （下面是正常的计算逻辑，这里简化，只是为了让 kernel 完整）
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(x_ptr + offsets, x + 1.0, mask=mask)


if __name__ == "__main__":
    print("=" * 55)
    print("Experiment: use tiny data, launch a few Blocks, watch pid")
    print("=" * 55)

    # 故意用小数据：20 个元素，每块 8 个
    # → 需要 ceil(20/8) = 3 个 Block
    # → 应该看到 pid = 0, 1, 2 三个不同的值
    n = 20
    BLOCK_SIZE = 8
    x = torch.arange(n, dtype=torch.float32, device="cuda")

    num_blocks = triton.cdiv(n, BLOCK_SIZE)
    print(f"n = {n}, BLOCK_SIZE = {BLOCK_SIZE}")
    print(f"Need {num_blocks} Blocks, so we should see {num_blocks} different pid values\n")
    print("--- Below: each Block prints its own pid (order may be random) ---")

    grid = (num_blocks,)
    show_pid_kernel[grid](x, n, BLOCK_SIZE=BLOCK_SIZE)
    torch.cuda.synchronize()  # 等所有 Block 跑完

    print("--- print finished ---")
    print("=" * 55)
