"""
图解：单个 Block 到底读取了 A 和 B 的哪些数据？
用一个 6x4 @ 4x6 的小矩阵，BLOCK_M=BLOCK_N=2, BLOCK_K=2
看 Block(0,0) 这个负责 C 左上角 2x2 方块的 Block，需要读哪些数据
"""
import numpy as np

# 构造好认的矩阵：A 元素 = 行*10+列，B 元素 = 行*10+列
M, K, N = 6, 4, 6
A = np.array([[r * 10 + c for c in range(K)] for r in range(M)])
B = np.array([[r * 10 + c for c in range(N)] for r in range(K)])

print("=" * 60)
print("矩阵 A (6x4)：元素值 = 行号*10+列号，方便辨认")
print(A)
print("\n矩阵 B (4x6)：")
print(B)
print("=" * 60)

BLOCK_M, BLOCK_N, BLOCK_K = 2, 2, 2

# 聚焦 Block(pid_m=0, pid_n=0)：负责 C 的左上角 2x2 方块
pid_m, pid_n = 0, 0
print(f"\n【聚焦 Block(pid_m={pid_m}, pid_n={pid_n})】")
print(f"它负责计算 C 的方块：C[行{pid_m*BLOCK_M}:{pid_m*BLOCK_M+BLOCK_M}, "
      f"列{pid_n*BLOCK_N}:{pid_n*BLOCK_N+BLOCK_N}]")

offs_m = pid_m * BLOCK_M + np.arange(BLOCK_M)   # A 要取的行
offs_n = pid_n * BLOCK_N + np.arange(BLOCK_N)   # B 要取的列
print(f"\n这个 Block 需要：")
print(f"  - A 的第 {offs_m.tolist()} 行（一个横条，但要沿K分块读）")
print(f"  - B 的第 {offs_n.tolist()} 列（一个竖条，但要沿K分块读）")

print("\n" + "-" * 60)
print("现在沿 K 方向循环，看每一步读了什么、算了什么：")
print("-" * 60)

accumulator = np.zeros((BLOCK_M, BLOCK_N))
step = 0
for k in range(0, K, BLOCK_K):
    step += 1
    offs_k = k + np.arange(BLOCK_K)
    # A 子块：A[offs_m, offs_k]
    a_block = A[np.ix_(offs_m, offs_k)]
    # B 子块：B[offs_k, offs_n]
    b_block = B[np.ix_(offs_k, offs_n)]

    print(f"\n  [第{step}次循环] k = {k}")
    print(f"    读 A 子块 A[行{offs_m.tolist()}, 列{offs_k.tolist()}] =")
    print(f"        {a_block.tolist()}")
    print(f"    读 B 子块 B[行{offs_k.tolist()}, 列{offs_n.tolist()}] =")
    print(f"        {b_block.tolist()}")
    partial = a_block @ b_block
    print(f"    子块相乘 = {partial.tolist()}")
    accumulator += partial
    print(f"    累加器现在 = {accumulator.tolist()}")

print("\n" + "=" * 60)
print(f"循环结束！这个 Block 算出的 C 方块 = ")
print(accumulator.astype(int))

# 验证：和完整矩阵乘法的左上角对比
C_full = A @ B
print(f"\n完整 C = A@B 的左上角 2x2 方块 = ")
print(C_full[:2, :2])
print("\n两者一致 -> 证明这个 Block 确实只用 A的几行+B的几列 就算出了它的方块！")
print("=" * 60)
