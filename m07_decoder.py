"""
模块 07 · 解码器 Decoder = N × DecoderLayer
================================================================================
【解码器干什么】
解码器负责“一边参考源句、一边生成目标句”。它和编码器最大的不同是多了一个
“交叉注意力”子层，用来把编码器读出的源句信息(memory)接进来。

每个 DecoderLayer 有三个子层，各带 Add & Norm：
    1. 掩码自注意力 (masked self-attention)：
       目标端自己关注自己，但用 tgt_mask 挡住未来（防偷看 + 屏蔽 pad）。
       这保证“生成第 i 个词时只依赖已经生成的前 i-1 个词”，与推理时的自回归一致。

    2. 交叉注意力 (cross-attention)：
       Query 来自解码器当前的表示，Key/Value 来自编码器输出 memory。
       直觉：解码端拿着“我现在想生成什么”去源句里检索“哪些源词最相关”，
       把相关源信息取过来——翻译时的“对齐”就发生在这里。
       用 src_mask 屏蔽源端的 <pad>。

    3. 前馈网络 FFN：逐位置非线性加工（同编码器）。

  x ─▶[masked self-attn]─▶(A&N)─▶[cross-attn(memory)]─▶(A&N)─▶[FFN]─▶(A&N)─▶ 输出

运行：python m07_decoder.py
"""
import torch
import torch.nn as nn
from m03_multihead_attention import MultiHeadAttention
from m04_feedforward import PositionwiseFeedForward, AddNorm
from m05_encoder import clones


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)   # 子层1：掩码自注意力
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)  # 子层2：交叉注意力
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)         # 子层3：前馈
        # 三个子层，三个独立的 Add&Norm
        self.addnorm1 = AddNorm(d_model, dropout)
        self.addnorm2 = AddNorm(d_model, dropout)
        self.addnorm3 = AddNorm(d_model, dropout)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        # x      : 解码器这一层的输入 (B, T, d_model)
        # memory : 编码器最终输出 (B, S, d_model)，整个解码过程中不变

        # 子层 1：掩码自注意力。Q=K=V=x；tgt_mask 同时挡住未来和目标端 pad。
        x = self.addnorm1(x, self.self_attn(x, x, x, tgt_mask))

        # 子层 2：交叉注意力。Q=x（来自解码器），K=V=memory（来自编码器）。
        #   这是“信息从源句流向目标句”的唯一通道；src_mask 屏蔽源端 pad。
        #   注意此处注意力矩阵形状是 (B, h, T, S)：T 个目标位置 × S 个源位置。
        x = self.addnorm2(x, self.cross_attn(x, memory, memory, src_mask))

        # 子层 3：前馈
        x = self.addnorm3(x, self.ffn(x))
        return x


class Decoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        super().__init__()
        self.layers = clones(DecoderLayer(d_model, num_heads, d_ff, dropout), num_layers)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        # 逐层前向。注意每一层用的都是同一个 memory（编码器只跑一次）。
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x  # (B, T, d_model)


if __name__ == "__main__":
    torch.manual_seed(0)
    from m06_masks import make_subsequent_mask
    B, S, T, d_model = 2, 7, 5, 32
    dec = Decoder(d_model, num_heads=4, d_ff=128, num_layers=3, dropout=0.0)

    memory = torch.randn(B, S, d_model)          # 假装是编码器输出（源句 S=7）
    tgt = torch.randn(B, T, d_model)             # 假装是目标端嵌入（目标 T=5）
    tgt_mask = make_subsequent_mask(T)           # (1,1,T,T) 因果掩码
    out = dec(tgt, memory, src_mask=None, tgt_mask=tgt_mask)
    print("memory   :", tuple(memory.shape))     # (2, 7, 32)
    print("tgt 输入 :", tuple(tgt.shape))         # (2, 5, 32)
    print("解码输出 :", tuple(out.shape))         # (2, 5, 32) —— 长度跟着目标端 T 走
