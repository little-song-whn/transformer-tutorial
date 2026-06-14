"""
模块 06 · 掩码 Masks：padding mask + 因果(下三角) mask
================================================================================
【先澄清一个常见误区：注意力分数表是“位置 × 位置”，不是“位置 × 词表”】
  词表(vocab)只在最开头(查表成向量)和最末尾(投影回词表选词)出现；注意力内部完全不碰词表。
  Q/K/V 的行数 = 当前这句话的【序列长度 L】，不是词表大小。所以 scores 是 (Lq, Lk)，
  即“第 i 个位置的 query” 对 “第 j 个位置的 key” 的相似度——行列都是序列位置。
  默认每个 query 确实对序列里所有位置都算了点积（全连接，连未来位置也算了）。

【那 mask 怎么实现“因果”？关键：它不改变“算了哪些点积”，只改变“哪些能在 softmax 后存活”】
  下三角 mask 把“未来位置(上三角, j>i)”的分数填成 -1e9(≈-∞)；softmax 里 exp(-∞)≈0，
  这些位置权重就≈0。而 output[i]=Σ_k attn[i,k]·value[k] 是按权重加权求和，权重 0 的位置
  其 value 完全不进入 output[i] → 位置 i 的输出只由 ≤ i 的位置决定 = 因果。
  为什么是“下三角”？行 i=query、列 j=key，“只能看 j≤i”正是主对角线及左下方 = 下三角；
  j>i(未来)恰是右上的上三角，被屏蔽。

【掩码到底在屏蔽什么】
注意力默认让每个位置看到所有位置，但有两类位置“不该看”：

  1. padding mask（填充掩码）：一个 batch 里句子长短不一，短句要用 <pad>(这里=0)
     补齐到同样长度。这些填充位没有真实含义，注意力不该把权重分给它们，
     否则会引入噪声。→ 屏蔽掉所有 <pad> 位置。

  2. subsequent / causal mask（后续掩码 / 因果掩码，下三角）：
     解码器是“自回归”的——推理时一个词一个词往外蹦，第 i 步只知道前面已生成的词。
     训练时我们为了并行，把整句真值一次性喂进去，但必须用掩码挡住“未来”，
     让第 i 个位置只能看到 <= i 的位置。否则模型训练时能偷看答案（看到后面的词），
     推理时没有未来可看，立刻露馅。→ 屏蔽每个位置的“右边(未来)”。

【约定（务必记住）】
  mask 里 True/1 = 保留可见，False/0 = 屏蔽。
  所有 mask 形状都做成能广播到注意力分数 (B, num_heads, Lq, Lk) 的样子，
  即 (B,1,1,L)（只屏蔽 key 维）或 (B,1,L,L)（query×key 都管）。
  中间那些 1 就是留给 num_heads / Lq 维去广播的。

运行：python m06_masks.py
"""
import torch


def make_pad_mask(seq, pad_idx=0):
    """
    生成 padding 掩码。
    seq: (B, L) 的 token ID。 (seq != pad_idx) 得到 (B, L) 的布尔张量：非 pad 处为 True。
    两次 unsqueeze 把它变成 (B, 1, 1, L)：
      · 倒数第一维 L 对应注意力的 key 维（Lk）→ 屏蔽“被关注的填充位”；
      · 中间补的两个 1 维，广播时会自动扩展成 num_heads 和 Lq。
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_subsequent_mask(size):
    """
    生成因果(下三角)掩码，形状 (1, 1, size, size)。
    torch.tril(下三角，含对角线)把矩阵的下三角设 1、上三角设 0：
        行 = query 位置 i，列 = key 位置 j；
        [i, j] = 1 当且仅当 j <= i，即“位置 i 只能看到不晚于自己的位置 j”。
    .bool() 转成布尔，配合上面的 True=可见约定。
    最前面的两个 1 维同样是留给 batch 和 num_heads 广播用。
    """
    attn_shape = (1, 1, size, size)
    return torch.tril(torch.ones(attn_shape)).bool()


def make_tgt_mask(tgt, pad_idx=0):
    """
    解码器目标端的掩码 = padding 掩码 与 因果掩码 的“逻辑与”。
    一个位置只有“既不是 pad，又没在偷看未来”时才可见。
      pad: (B, 1, 1, L)   —— 屏蔽目标句里的 <pad>
      sub: (1, 1, L, L)   —— 屏蔽未来
    两者用 & 做按位与，靠广播得到 (B, 1, L, L)：
      pad 的 (..,1,L) 广播到 (..,L,L)，sub 的 batch 维 1 广播到 B。
    """
    pad = make_pad_mask(tgt, pad_idx)                          # (B, 1, 1, L)
    sub = make_subsequent_mask(tgt.size(1)).to(tgt.device)     # (1, 1, L, L)，注意搬到同一设备
    return pad & sub                                          # (B, 1, L, L)


if __name__ == "__main__":
    # 造一个 batch：第二个句子较短，末尾用 0 填充
    tgt = torch.tensor([[1, 5, 6, 7],
                        [1, 8, 0, 0]])
    print("pad mask (B,1,1,L)  —— 0 处(pad)为 0，其余为 1:")
    print(make_pad_mask(tgt).int())

    print("\nsubsequent mask (1,1,L,L) 下三角  —— 每行只能看到自己及左边:")
    print(make_subsequent_mask(4).int()[0, 0])

    print("\ntgt mask (B,1,L,L) 第 2 个样本（既屏蔽未来又屏蔽 pad，注意最后两列全 0）:")
    print(make_tgt_mask(tgt).int()[1, 0])
