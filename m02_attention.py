"""
模块 02 · Scaled Dot-Product Attention（缩放点积注意力）—— Transformer 的心脏
================================================================================
【一句话直觉】
每个位置先“提一个问题”(query)，去和所有位置的“标签”(key)比对相似度，
相似度越高说明越相关；把这些相似度归一化成权重(softmax)，再用权重去对所有位置的
“内容”(value)做加权平均。于是每个位置的新表示 = “我最该关注的那些位置的内容的混合”。

    Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V

【Q / K / V 是什么，用图书馆打比方】
  · Query (Q)：你心里想查的东西（“我想找关于猫的书”）。
  · Key   (K)：每本书书脊上的标签（“狗”“猫”“天文”…）。
  · Value (V)：书的实际内容。
  流程：拿 Q 和每个 K 比相似度 → 算出该看哪些书的权重 → 按权重把这些书的 V 混合起来。
  在自注意力(self-attention)里，Q、K、V 都来自同一句话本身（每个词既是提问者，
  也是被查询的对象，也提供内容）。

【为什么要除以 √d_k？（这是“Scaled”的由来，很关键）】
  Q·K 是 d_k 个数相乘再相加。若 Q、K 各维大致独立、方差为 1，则点积的方差≈d_k，
  d_k 越大点积的数值就越大、越分散。数值过大时 softmax 会进入“饱和区”：
  几乎把全部权重压到一个位置上，其余位置梯度≈0，模型学不动（梯度消失）。
  除以 √d_k 把点积方差从 d_k 拉回约 1，让 softmax 输出更平滑、梯度更健康。

【mask（掩码）干什么】
  有些位置不该被看到（比如句子末尾的填充符 <pad>，或自回归解码时的“未来词”）。
  做法：在 softmax 之前，把这些位置的分数设成一个极大的负数(-1e9 近似 -∞)，
  这样 exp(-∞)=0，softmax 后它们的权重就≈0，相当于“看不见”。

运行：python m02_attention.py
"""
import math
import torch
import torch.nn.functional as F


def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    """
    参数（前面的 ... 表示任意多的前置维度，比如 batch、多头，函数对它们透明）：
      query: (..., Lq, d_k)   —— Lq 个 query，每个 d_k 维
      key:   (..., Lk, d_k)   —— Lk 个 key，  维度必须和 query 一样(d_k) 才能做点积
      value: (..., Lk, d_v)   —— Lk 个 value（个数和 key 一致，因为一一对应）
      mask:  可广播到 (..., Lq, Lk)；值为 0/False 的位置会被屏蔽
      dropout: 可选的 nn.Dropout，作用在注意力权重上
    返回:
      output: (..., Lq, d_v)  —— 每个 query 得到的“加权混合内容”
      attn:   (..., Lq, Lk)   —— 注意力权重矩阵（每行是一个 query 对所有 key 的关注分布）

    【关于下面两次 torch.matmul —— 它就是“矩阵乘法”，是本函数的算力核心】
      · 二维：matmul((m,n),(n,p)) = (m,p)，标准矩阵乘，中间维 n 必须相等
        （结果[i,j] = 左矩阵第 i 行 · 右矩阵第 j 列 的点积）。
      · 高维(本函数的情形)：只把【最后两维】当矩阵，前面所有维度(...，即 batch、多头)
        当 batch，对每一组独立做一次矩阵乘——所以 B 个句子 × h 个头能一次并行算完。
        例：(B,h,Lq,d_k) @ (B,h,d_k,Lk) = (B,h,Lq,Lk)，等价于 B×h 个小矩阵乘法。
      · 注意 matmul(≈运算符 @) 不是逐元素乘 `*`，也不是只对一维向量的 torch.dot。
      本函数用它做两件事：① 算所有 query-key 相似度(步骤1)；② 按权重加权混合 value(步骤4)。
    """
    d_k = query.size(-1)   # 取最后一维 = 每个 query/key 的维度，用于缩放

    # 1) 相似度打分：Q 和 K 的点积，再除以 √d_k。【matmul 第一次用途】
    #    key.transpose(-2, -1)：把 key 的最后两维转置，(...,Lk,d_k) → (...,d_k,Lk)，
    #    目的是让中间维 d_k 对齐才能相乘。matmul 一次把“每个 query 对每个 key”的
    #    相似度全表算出来：(...,Lq,d_k) @ (...,d_k,Lk) = (...,Lq,Lk)，[q,k]项=两向量点积。
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)  # (..., Lq, Lk)

    # 2) 掩码：把不该看的位置(mask==0)的分数填成极小值，softmax 后≈0。
    #    masked_fill 不改原张量形状，只按 mask 的 True/False 选择性替换数值；
    #    mask 会从它的形状广播到 scores 的 (..., Lq, Lk)。
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 3) 在最后一维(Lk，即“所有 key”那一维)上做 softmax，
    #    把每个 query 的一行分数变成和为 1 的概率分布 = 注意力权重。
    #    dim=-1 很重要：是“每个 query 对所有 key”归一化，而不是反过来。
    attn = F.softmax(scores, dim=-1)                                       # (..., Lq, Lk)
    if dropout is not None:
        attn = dropout(attn)   # 训练时随机丢弃一些注意力连接，正则化

    # 4) 用权重对 value 做加权求和。【matmul 第二次用途】
    #    (...,Lq,Lk) @ (...,Lk,d_v) = (...,Lq,d_v)，中间维 Lk 对齐。
    #    第 q 行输出 = Σ_k attn[q,k] · value[k]，即“按关注度混合各位置的内容”——
    #    矩阵乘法天然就是“加权求和”，所以这一步用一次 matmul 一气呵成。
    output = torch.matmul(attn, value)                                    # (..., Lq, d_v)
    return output, attn


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, d_k = 1, 4, 8
    # 这里直接用随机向量当 Q/K/V，只为演示形状与数值性质（真实模型里它们由线性层算出）
    q = torch.randn(B, L, d_k)
    k = torch.randn(B, L, d_k)
    v = torch.randn(B, L, d_k)

    out, attn = scaled_dot_product_attention(q, k, v)
    print("output:", tuple(out.shape))            # (1, 4, 8)：Lq 个位置，每个 d_v 维
    print("attn  :", tuple(attn.shape))           # (1, 4, 4)：4 个 query × 4 个 key 的权重表
    # 验证 softmax 性质：每个 query 一行的权重之和应为 1
    print("每行权重和应为 1 :", attn.sum(-1).flatten().tolist())

    # ---- 因果(下三角)掩码演示：第 i 个位置只允许看 <= i 的位置（不能偷看未来）----
    # torch.tril 取下三角(含对角)，上三角为 0 → 被屏蔽。
    causal = torch.tril(torch.ones(L, L)).unsqueeze(0)  # (1, L, L)
    _, attn_m = scaled_dot_product_attention(q, k, v, mask=causal)
    print("因果注意力矩阵（上三角应为 0，说明未来被屏蔽）:")
    print(attn_m[0].round(decimals=2))
