"""
第 7 课 Part 3：FlashAttention Triton Kernel（简化版，前向）
融会贯通：二维分块(第5课) + tl.dot(第5课) + 归约(第4/6课) + online softmax(Part2)

核心：把 softmax(Q@K^T/sqrt(d)) @ V 融合成一个 kernel
     完整的 (N,N) 中间矩阵 S 永远不写入显存！
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qm, stride_qd,      # Q 的 stride（行、特征维）
    stride_km, stride_kd,
    stride_vm, stride_vd,
    stride_om, stride_od,
    N, d,                       # 序列长度、特征维度
    scale,                      # 1/sqrt(d)
    BLOCK_M: tl.constexpr,      # 每个 Block 处理多少行 Q
    BLOCK_N: tl.constexpr,      # 每次遍历多少行 K/V
    BLOCK_D: tl.constexpr,      # 特征维度（取 >= d 的 2 的幂）
):
    # ---- 我负责哪一块 Q 的行 ----
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 这块 Q 的行号
    offs_d = tl.arange(0, BLOCK_D)                      # 特征维索引

    # ---- 读取这一块 Q（整块常驻，不变）----
    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = (offs_m[:, None] < N) & (offs_d[None, :] < d)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)        # (BLOCK_M, BLOCK_D)

    # ---- 初始化 online softmax 的三个状态（向量，每行一个）----
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)  # 当前最大值
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)                # 当前指数和
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)        # 当前加权输出

    # ============================================================
    # 内层循环：遍历所有 K/V 块 —— 这就是 Part 2 的 online softmax！
    # ============================================================
    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)        # 当前 K/V 块的行号

        # ---- 读 K 块、V 块 ----
        k_ptrs = K_ptr + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kd
        k_mask = (offs_n[:, None] < N) & (offs_d[None, :] < d)
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)     # (BLOCK_N, BLOCK_D)

        v_ptrs = V_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=k_mask, other=0.0)     # (BLOCK_N, BLOCK_D)

        # ---- 步骤1：算分数子块 S = Q_block @ K_block^T （第5课 tl.dot）----
        # q:(M,D) @ k^T:(D,N) = s:(M,N)  —— 这个子块算完即用即弃！
        s = tl.dot(q, tl.trans(k)) * scale              # (BLOCK_M, BLOCK_N)
        # 屏蔽越界的 K 列（填 -inf，softmax 中变 0）
        s = tl.where(offs_n[None, :] < N, s, -float("inf"))

        # ---- 步骤2：online softmax 更新（对应 Part2 的 6 步）----
        m_block = tl.max(s, axis=1)                      # ① 这块的局部行最大值
        m_new = tl.maximum(m_i, m_block)                 # ② 更新全局最大值
        alpha = tl.exp(m_i - m_new)                      # ③ 修正系数 exp(m-m')
        p = tl.exp(s - m_new[:, None])                   # ④ 这块的指数 (M,N)
        l_block = tl.sum(p, axis=1)                      # 这块的指数和

        # ⑤ 更新总和与输出：旧的×修正系数 + 新的
        l_i = l_i * alpha + l_block
        acc = acc * alpha[:, None] + tl.dot(p, v)        # p:(M,N)@v:(N,D)=(M,D)

        # ⑥ 更新最大值
        m_i = m_new

    # ---- 循环结束：归一化得到最终输出 ----
    acc = acc / l_i[:, None]

    # ---- 写回输出 ----
    o_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc, mask=q_mask)


def flash_attention(Q, K, V):
    """Q, K, V: (N, d)"""
    N, d = Q.shape
    O = torch.empty_like(Q)
    scale = 1.0 / (d ** 0.5)

    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_D = triton.next_power_of_2(d)

    grid = (triton.cdiv(N, BLOCK_M),)   # 每个 Block 处理一块 Q 行
    flash_attention_kernel[grid](
        Q, K, V, O,
        Q.stride(0), Q.stride(1),
        K.stride(0), K.stride(1),
        V.stride(0), V.stride(1),
        O.stride(0), O.stride(1),
        N, d, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )
    return O


# ---- 标准 attention 参考实现（标准答案）----
def standard_attention(Q, K, V):
    d = Q.shape[-1]
    S = (Q @ K.transpose(-2, -1)) / (d ** 0.5)
    P = torch.softmax(S, dim=-1)
    return P @ V


if __name__ == "__main__":
    print("=" * 60)
    print(" Lesson 7 Part 3: FlashAttention Kernel")
    print("=" * 60)

    torch.manual_seed(0)

    # ---- 正确性验证 ----
    print("\n[Correctness] FlashAttention vs Standard Attention:")
    for N, d in [(128, 64), (512, 64), (1024, 128), (2048, 64)]:
        Q = torch.randn(N, d, device="cuda")
        K = torch.randn(N, d, device="cuda")
        V = torch.randn(N, d, device="cuda")

        O_flash = flash_attention(Q, K, V)
        O_ref = standard_attention(Q, K, V)

        max_diff = torch.max(torch.abs(O_flash - O_ref)).item()
        rel_err = (torch.norm(O_flash - O_ref) / torch.norm(O_ref)).item()
        status = "PASS" if rel_err < 1e-2 else "FAIL"
        print(f"  N={N:>5}, d={d:>3}: max_diff={max_diff:.4f}, "
              f"rel_err={rel_err:.6f}  [{status}]")

    print("=" * 60)
    print("rel_err 很小 => 我们的 FlashAttention 算对了！(TF32 有微小误差)")
    print("=" * 60)
