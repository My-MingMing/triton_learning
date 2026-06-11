import sys

print("=" * 50)
print("Python:", sys.version)
print("=" * 50)

# 检查 PyTorch
try:
    import torch
    print("[OK] PyTorch:", torch.__version__)
    print("     CUDA available:", torch.cuda.is_available())
    print("     CUDA version:", torch.version.cuda)
    if torch.cuda.is_available():
        print("     GPU:", torch.cuda.get_device_name(0))
        cap = torch.cuda.get_device_capability(0)
        print("     Compute Capability:", f"{cap[0]}.{cap[1]}")
except ImportError:
    print("[MISSING] PyTorch not installed")

print("-" * 50)

# 检查 Triton
try:
    import triton
    print("[OK] Triton:", triton.__version__)
except ImportError:
    print("[MISSING] Triton not installed")

print("=" * 50)
