import torch
import triton
import triton.language as tl

print("=" * 55)
print("[1] Version Check")
print("    PyTorch:", torch.__version__)
print("    Triton :", triton.__version__)
print("    GPU    :", torch.cuda.get_device_name(0))
print("=" * 55)

# 定义一个最简单的 Triton kernel：把每个元素 +1
@triton.jit
def add_one_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + 1.0, mask=mask)

print("[2] Compiling & Running a real Triton kernel on GPU...")

# 准备数据（放在 GPU 上）
n = 1024
x = torch.arange(n, dtype=torch.float32, device="cuda")
out = torch.empty_like(x)

# 启动 kernel
BLOCK_SIZE = 256
grid = (triton.cdiv(n, BLOCK_SIZE),)
add_one_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
torch.cuda.synchronize()

# 验证结果是否正确（每个元素应该 = 原值 + 1）
expected = x + 1.0
if torch.allclose(out, expected):
    print("    [SUCCESS] Kernel ran correctly on GPU!")
    print("    Input  [:5]:", x[:5].tolist())
    print("    Output [:5]:", out[:5].tolist())
else:
    print("    [FAIL] Result mismatch!")

print("=" * 55)
print(">>> Triton is fully working. Ready to learn! <<<")
print("=" * 55)
