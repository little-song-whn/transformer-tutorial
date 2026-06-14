"""
模块 04 · 前馈网络 FFN + 残差连接 + 层归一化 (Add & Norm)
================================================================================
【分工：注意力 vs FFN】
  · 注意力(attention)：负责“跨位置混合信息”——让每个 token 看别的 token，交换上下文。
  · 前馈网络(FFN)    ：负责“在每个位置内部做非线性加工”——对每个 token 的向量
    单独做一次“升维→非线性→降维”，提取更复杂的特征。它不看别的位置。
  两者交替堆叠：先横向交流(attn)，再各自消化(FFN)，是 Transformer 一层的基本节奏。

------------------------------------------------------------
PositionwiseFeedForward（逐位置前馈）:
    FFN(x) = max(0, x·W1 + b1)·W2 + b2     # 就是两层全连接夹一个 ReLU
  · “Positionwise(逐位置)”=对序列里每个位置用的是同一套 W1/W2（参数共享），
    且各位置独立计算，互不影响。可以理解成对每个 token 向量套同一个小 MLP。
  · 中间维度 d_ff 通常是 d_model 的 4 倍（论文 512→2048→512）：先把信息“摊开”到
    更高维空间做非线性变换，再压缩回来，表达能力更强。

------------------------------------------------------------
AddNorm（残差连接 + 层归一化，原论文的 post-norm 写法）:
    output = LayerNorm( x + Dropout(Sublayer(x)) )
  · 残差连接 (x + ...)：给梯度留一条“高速公路”。深层网络若没有残差，梯度回传时
    层层相乘容易消失/爆炸；加上 x 后，至少有一条恒等通路让梯度直达底层，
    所以才能把网络堆到几十上百层。这就是 ResNet 的核心思想。
  · LayerNorm（层归一化）：对“每个 token 自己的 d_model 个特征”做归一化
    （减均值、除标准差，再用可学习的 γ、β 缩放平移），让每层输入分布稳定，训练更快更稳。
  · 为什么用 LayerNorm 而不是 BatchNorm？BatchNorm 要在 batch 维上统计均值方差，
    依赖同 batch 里的其他样本，且对变长序列、小 batch 很不友好；
    LayerNorm 只在单个 token 的特征维上统计，与 batch 大小、序列长度无关，更适合 NLP。

【备注】现代实现多用 pre-norm：x + Sublayer(LayerNorm(x))（归一化放进残差分支里），
更易训练、更易堆深。本教程忠实原论文，用 post-norm。

运行：python m04_feedforward.py
"""
import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)   # 升维：d_model → d_ff（通常 ×4）
        self.fc2 = nn.Linear(d_ff, d_model)   # 降维：d_ff → d_model，回到原维度
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 数据流：(B, L, d_model) →fc1→ (B, L, d_ff) →ReLU→ dropout →fc2→ (B, L, d_model)
        # torch.relu 提供非线性（没有它，两层线性叠加仍只是一个线性变换，等于白堆）。
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))


class AddNorm(nn.Module):
    """
    残差 + LayerNorm 的封装。典型用法：
        x = addnorm(x, sublayer(x))
    其中 sublayer 是注意力或 FFN。注意 sublayer 的输出在外面算好后传进来，
    这里只负责“加回输入 x、做 dropout、再归一化”。
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)     # 在最后一维(d_model)上归一化
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_out):
        # x            ：子层的“输入”（残差要加回的原始信号）
        # sublayer_out ：子层的“输出”（注意力/FFN 算出来的增量）
        # 先对子层输出 dropout，加回 x（残差），最后 LayerNorm。
        return self.norm(x + self.dropout(sublayer_out))


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, d_model, d_ff = 2, 6, 32, 128
    ffn = PositionwiseFeedForward(d_model, d_ff, dropout=0.0)
    addnorm = AddNorm(d_model, dropout=0.0)

    x = torch.randn(B, L, d_model)
    y = addnorm(x, ffn(x))          # 模拟一层里“FFN 子层 + Add&Norm”的用法
    print("输入 :", tuple(x.shape))                 # (2, 6, 32)
    print("输出 :", tuple(y.shape))                 # (2, 6, 32) —— 形状不变
    # LayerNorm 之后，每个位置的特征向量均值≈0（标准差≈1，这里只验证均值）
    print("逐位置均值≈0:", y.mean(-1).abs().max().item() < 1e-5)
