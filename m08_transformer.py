"""
模块 08 · 完整 Transformer 组装（Encoder–Decoder + 输出层）
================================================================================
把前面所有积木拼成完整模型。整体结构（经典 encoder-decoder，如机器翻译）：

  src ─[src_embed]─▶[Encoder]─▶ memory
                                   │ (作为交叉注意力的 K, V)
  tgt ─[tgt_embed]─▶[Decoder]◀────┘ ─▶[Generator: Linear+log_softmax]─▶ 词表概率

【完整前向的张量形状（强烈建议对照着记）】
  src (B,S) ─embed▶ (B,S,d) ─encoder▶ memory (B,S,d)
  tgt (B,T) ─embed▶ (B,T,d) ─decoder(memory)▶ (B,T,d) ─generator▶ (B,T,V)
  最终 (B, T, V)：对目标序列每个位置，给出“下一个词是词表中各词”的概率分布。

【几个工程细节】
  · src_embed / tgt_embed 用 nn.Sequential 把“词嵌入”和“位置编码”串起来，
    源端和目标端各有一套（词表、参数都独立）。
  · 提供 encode / decode 两个分开的方法，是为了推理(自回归解码)时复用：
    编码器只需对源句跑一次得到 memory，之后解码每一步都重用它，不必重算（见 m09）。
  · 输出层 Generator 把 d_model 投影到词表大小 V，再做 log_softmax。

运行：python m08_transformer.py
"""
import torch
import torch.nn as nn
from m01_embeddings import TokenEmbedding, PositionalEncoding
from m05_encoder import Encoder
from m07_decoder import Decoder


class Generator(nn.Module):
    """
    输出层：把解码器输出的 d_model 维向量投影到 vocab_size 维（每个词一个分数/logit），
    再做 log_softmax 转成“对数概率”。
    用 log_softmax 而非普通 softmax，是为了配合下游的 NLLLoss（负对数似然损失）：
    NLLLoss 期望输入就是 log 概率，log_softmax + NLLLoss 数值上比 softmax 更稳定，
    等价于直接用 CrossEntropyLoss。
    """

    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)   # 在词表维(最后一维)归一化


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, num_heads=8,
                 d_ff=2048, num_layers=6, dropout=0.1, max_len=5000):
        super().__init__()
        # 源端输入处理：词嵌入 → 位置编码
        self.src_embed = nn.Sequential(
            TokenEmbedding(src_vocab, d_model),
            PositionalEncoding(d_model, max_len, dropout),
        )
        # 目标端输入处理：另一套词嵌入 → 位置编码
        self.tgt_embed = nn.Sequential(
            TokenEmbedding(tgt_vocab, d_model),
            PositionalEncoding(d_model, max_len, dropout),
        )
        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers, dropout)
        self.decoder = Decoder(d_model, num_heads, d_ff, num_layers, dropout)
        self.generator = Generator(d_model, tgt_vocab)
        self._reset_parameters()

    def _reset_parameters(self):
        # Xavier(Glorot)均匀初始化：让每层输入输出方差大致一致，避免一开始就梯度爆炸/消失。
        # 只初始化 ≥2 维的权重矩阵（跳过 1 维的偏置和 LayerNorm 的 γ/β），是论文常用做法。
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        # 源句 → 嵌入 → 编码器 → memory。推理时只需调用一次。
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        # 目标前缀 → 嵌入 → 解码器(带 memory) → (B, T, d_model)
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # 训练时的完整一遍：编码 → 解码 → 投影到词表。
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.generator(out)  # (B, T, tgt_vocab) 的对数概率


if __name__ == "__main__":
    torch.manual_seed(0)
    from m06_masks import make_pad_mask, make_tgt_mask
    B, S, T, V = 2, 7, 5, 50
    # 用一个小配置快速验证能跑通（真实论文规模见 README）
    model = Transformer(V, V, d_model=64, num_heads=4, d_ff=128, num_layers=2, dropout=0.0)

    src = torch.randint(1, V, (B, S))   # 随机源句（避开 0，0 留给 pad）
    tgt = torch.randint(1, V, (B, T))   # 随机目标句
    src_mask = make_pad_mask(src)       # 源端 padding 掩码
    tgt_mask = make_tgt_mask(tgt)       # 目标端 padding + 因果 掩码

    out = model(src, tgt, src_mask, tgt_mask)
    print("参数量    :", f"{sum(p.numel() for p in model.parameters()):,}")
    print("src       :", tuple(src.shape))     # (2, 7)
    print("tgt       :", tuple(tgt.shape))     # (2, 5)
    print("输出 logp :", tuple(out.shape))     # (2, 5, 50) → (B, T, V)
