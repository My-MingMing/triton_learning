"""
第 7 课 Part 2：纯 NumPy 理解 Online Softmax（不碰 GPU，先懂算法）
证明：分块在线计算 == 标准一次性计算

场景：模拟 attention 一行的计算 softmax(S_row) @ V
  S_row: 一行注意力分数 (N,)
  V    : (N, d)
  输出 : (d,)
"""
import numpy as np
np.random.seed(0)

N, d = 12, 4          # 一行有 12 个分数，V 是 12x4
S_row = np.random.randn(N) * 2   # 一行注意力分数
V = np.random.randn(N, d)         # value 矩阵

print("=" * 65)
print(" Online Softmax 验证：分块计算 vs 标准计算")
print("=" * 65)

# ============================================================
# 方法 A：标准一次性计算（标准答案）
# ============================================================
def standard(S_row, V):
    m = np.max(S_row)                # 看整行求最大值
    p = np.exp(S_row - m)            # 指数
    l = np.sum(p)                    # 看整行求和
    o = (p / l) @ V                  # softmax 加权求和
    return o

o_standard = standard(S_row, V)
print("\n[方法A] 标准计算（一次看全整行）：")
print("  输出 =", o_standard)

# ============================================================
# 方法 B：Online Softmax（分块计算，每次只看一块）
# ============================================================
def online(S_row, V, block_size=4):
    N, d = V.shape
    # 维护的状态：
    m = -np.inf              # 当前最大值
    l = 0.0                  # 当前指数和
    o = np.zeros(d)          # 当前加权输出

    num_blocks = N // block_size
    for b in range(num_blocks):
        # 取出当前块
        start = b * block_size
        s_block = S_row[start:start + block_size]   # 这一块的分数 (block_size,)
        v_block = V[start:start + block_size]        # 这一块的 V (block_size, d)

        # ---- ① 这一块的局部最大值 ----
        m_block = np.max(s_block)

        # ---- ② 更新全局最大值 ----
        m_new = max(m, m_block)

        # ---- ③ 修正系数 ----
        correction = np.exp(m - m_new)   # 旧值的修正系数（m=-inf时为0，符合预期）

        # ---- ④ 当前块基于新最大值的指数 ----
        p_block = np.exp(s_block - m_new)    # (block_size,)
        l_block = np.sum(p_block)

        # ---- ⑤ 更新总和与输出（旧的乘修正系数 + 新的）----
        l = l * correction + l_block
        o = o * correction + p_block @ v_block

        # ---- ⑥ 更新最大值 ----
        m = m_new

        print(f"  处理块{b+1}/{num_blocks}: m={m:+.3f}, l={l:.3f}, "
              f"修正系数={correction:.3f}")

    # 最后归一化
    return o / l

print("\n[方法B] Online Softmax（每次只看一块，block_size=4）：")
o_online = online(S_row, V, block_size=4)
print("  输出 =", o_online)

# ============================================================
# 对比
# ============================================================
print("\n" + "=" * 65)
max_diff = np.max(np.abs(o_standard - o_online))
print(f"两种方法的最大差异 = {max_diff:.2e}")
if max_diff < 1e-10:
    print("[SUCCESS] 完全一致！Online Softmax 分块计算 == 标准计算！")
    print("=> 证明：不需要一次看到整行，分块也能算出正确的 softmax！")
else:
    print("[FAIL] 不一致")
print("=" * 65)

# 再用不同 block_size 验证鲁棒性
print("\n[额外验证] 不同 block_size 都应得到相同结果：")
for bs in [1, 2, 3, 4, 6, 12]:
    o = online(S_row, V, block_size=bs) if N % bs == 0 else None
    if o is not None:
        diff = np.max(np.abs(o_standard - o))
        print(f"  block_size={bs:>2}: 差异={diff:.2e}  {'OK' if diff<1e-10 else 'FAIL'}")
print("=" * 65)
