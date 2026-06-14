"""
模块 03 · 多头注意力 Multi-Head Attention
================================================================================
【为什么要“多头”？】
上一模块的单个注意力，只能学到“一种”关注模式（一套 Q/K/V 投影 → 一张注意力图）。
但语言里同时存在很多种关系：主谓搭配、指代消解（“它”指谁）、局部相邻、长程依赖……
一个头顾不过来。

多头的做法：把 d_model 维切成 h 份，每份 d_k = d_model / h 维，相当于开 h 个“小注意力”，
每个头在自己的低维子空间里独立地算一遍注意力，于是可以并行关注不同类型的关系。
最后把 h 个头的结果拼回 d_model 维，再过一个输出投影 W_O 融合。

    MultiHead(Q,K,V) = Concat(head_1, ..., head_h) · W_O
    head_i = Attention(Q·W_Qi, K·W_Ki, V·W_Vi)

注意：切成多头后总维度不变（h × d_k = d_model），所以多头注意力的计算量和单头相当，
几乎是“免费”地获得了多种关注模式——这正是它的精妙之处。

【为什么进多头之前要先用线性层 W_Q/W_K/W_V 投影一下 Q/K/V？三个原因】
  1) 这三个投影才是注意力层【真正可学习的核心】。若不投影、直接拿输入 x 算相似度，
     QKV 路径上就几乎没有可训练参数，模型无法学习“该怎么关注”。
  2) 打破对称，否则自注意力会退化成“人人只看自己”：
     自注意力里 Q=K=V 都来自同一个 x。若不投影，scores=x·xᵀ，对角线 [i,i]=‖xᵢ‖²
     天然是每行最大 → 每个位置的注意力都压在自己身上，是写死、学不动的退化模式。
     投影后 Q=x·W_Q、K=x·W_K，因 W_Q≠W_K，“我想找的(query)” 和 “我对外宣称的(key)”
     被映射到不同方向，qᵢ·kᵢ 不再天然最大，注意力才能灵活指向别的相关位置。
     （直觉：投影把点积从“向量和自己的相似度”解耦成“我要的 vs 你提供的”之间的可学习匹配。）
  3) 让每个头学不同的关注模式：大的 W_Q reshape 成多头后，等价于给每个头一个独立的
     d_model→d_k 投影。正因投影不同，各头才能投到不同子空间、学不同关系（语法/指代/局部…）；
     若不投影，所有头看的都是同一个 x·xᵀ，h 个头退化成 1 个头，“多头”就没意义了。
  输入端三个投影“分头进去”，输出端 W_O“融合出来”，一进一出对称配套。

【实现技巧（重要）】
不真的建 h 组小矩阵 W_Qi/W_Ki/W_Vi，而是用一个大的 Linear(d_model→d_model) 一次投影，
再 reshape 成 (B, h, L, d_k) 把它“切成”多头。数学上完全等价，但写起来简洁、跑起来高效
（一次大矩阵乘 > h 次小矩阵乘）。

运行：python m03_multihead_attention.py
"""
import torch
import torch.nn as nn
from m02_attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        # d_model 必须能被 num_heads 整除，否则没法均匀切成每头 d_k 维
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # 每个头的维度

        # 四个线性层：Q/K/V 各一个输入投影，最后一个 W_O 输出投影。
        # 每个都是 (d_model → d_model)，内部已经把“h 个头的投影”打包在一起了。
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # 缓存最近一次的注意力权重，方便事后可视化/调试（不参与计算）

    def forward(self, query, key, value, mask=None):
        B = query.size(0)   # batch size

        # 1) 线性投影 + 切多头。以 q 为例，分解看这一行做了什么：
        #    self.w_q(query)            : (B, L, d_model)        线性投影
        #    .view(B, -1, h, d_k)       : (B, L, h, d_k)         把最后一维 d_model 拆成 h×d_k
        #                                                        (-1 让 PyTorch 自动推断 L)
        #    .transpose(1, 2)           : (B, h, L, d_k)         把“头”这一维提到前面，
        #                                                        让每个头成为独立的 batch 维，
        #                                                        好让下面的注意力函数对每个头并行计算。
        q = self.w_q(query).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 2) 每个头各自做缩放点积注意力。
        #    scaled_dot_product_attention 里的 "..." 前置维度此时就是 (B, h)，
        #    它会对 B×h 个 (L, d_k) 子矩阵并行计算，互不干扰。
        #    mask 形状一般是 (B,1,1,Lk) 或 (B,1,Lq,Lk)，中间的 1 会广播到 h，
        #    所以同一套 mask 对所有头都生效。
        x, self.attn = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.dropout)
        # 此时 x: (B, h, L, d_k)，self.attn: (B, h, Lq, Lk)

        # 3) 拼回多头：把第 1) 步的切分逆过来。
        #    .transpose(1, 2)           : (B, L, h, d_k)
        #    .contiguous()              : 让内存连续（transpose 只改了步长视图，view 前需要连续内存）
        #    .view(B, -1, d_model)      : (B, L, d_model)   把 h×d_k 合并回 d_model
        x = x.transpose(1, 2).contiguous().view(B, -1, self.d_model)

        # 4) 输出投影 W_O：把拼接后的多头结果再混合一次，得到最终输出。
        return self.w_o(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, d_model, h = 2, 6, 32, 4
    mha = MultiHeadAttention(d_model, h, dropout=0.0)
    x = torch.randn(B, L, d_model)

    # 自注意力(self-attention)：让 Q=K=V 都等于同一个 x，
    # 即“序列里每个位置都去关注序列里所有位置（包括自己）”。
    out = mha(x, x, x)
    print("输入 :", tuple(x.shape))                    # (2, 6, 32)
    print("输出 :", tuple(out.shape))                  # (2, 6, 32) —— 形状不变，方便堆叠多层
    print("注意力权重 :", tuple(mha.attn.shape))        # (2, 4, 6, 6) → (B, h, Lq, Lk)
    # 每个头、每个 query 的权重行都应归一化为 1
    print("每个头每行权重和应为 1:",
          torch.allclose(mha.attn.sum(-1), torch.ones(B, h, L), atol=1e-5))
