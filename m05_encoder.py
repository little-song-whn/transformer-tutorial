"""
模块 05 · 编码器 Encoder = N × EncoderLayer
================================================================================
【编码器干什么】
编码器负责“读懂源句子”：把输入序列的每个 token 表示，逐层加工成融合了全句上下文的
新表示。最终输出叫 memory，会被解码器反复“查阅”。

每个 EncoderLayer 由两个子层串联，每个子层都包在 Add & Norm 里：
    1. 多头自注意力 (self-attention)：每个位置看序列里所有位置，横向交换信息
    2. 前馈网络 (FFN)：逐位置做非线性加工

  x ─▶[ self-attn ]─▶(Add&Norm)─▶[ FFN ]─▶(Add&Norm)─▶ 输出（喂给下一层）

【为什么要堆 N 层（论文 N=6）】
一层只能做有限的信息整合；像 CNN 越深感受野越大一样，Transformer 越深，
每个位置能间接整合到的上下文越丰富、越抽象（浅层抓局部/语法，深层抓语义/长程依赖）。
注意每层形状都保持 (B, S, d_model) 不变，所以可以无脑往上叠。

运行：python m05_encoder.py
"""
import copy
import torch
import torch.nn as nn
from m03_multihead_attention import MultiHeadAttention
from m04_feedforward import PositionwiseFeedForward, AddNorm


def clones(module: nn.Module, n: int) -> nn.ModuleList:
    """
    深拷贝出 n 个结构相同但参数【独立】的层。
    用 copy.deepcopy 而不是把同一个对象放 n 次——后者会共享参数（n 层其实是 1 层），
    那就失去了堆叠的意义。用 nn.ModuleList 包起来，PyTorch 才能正确登记这些子模块的参数。
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class EncoderLayer(nn.Module):
    """编码器的一层：自注意力子层 + 前馈子层，各自带 Add&Norm。"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        # 两个子层各需要一个独立的 Add&Norm（各有自己的 LayerNorm 参数）
        self.addnorm1 = AddNorm(d_model, dropout)
        self.addnorm2 = AddNorm(d_model, dropout)

    def forward(self, x, src_mask=None):
        # 子层 1：自注意力。Q=K=V=x（自己关注自己这句话的所有位置）。
        #   src_mask 用来屏蔽源句里的 <pad> 填充位（见 m06）。
        #   self_attn(x,x,x,src_mask) 是子层输出，addnorm1 把它加回 x 再归一化。
        x = self.addnorm1(x, self.self_attn(x, x, x, src_mask))
        # 子层 2：前馈网络，逐位置非线性加工，同样残差 + 归一化。
        x = self.addnorm2(x, self.ffn(x))
        return x


class Encoder(nn.Module):
    """N 个 EncoderLayer 串起来。"""

    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        super().__init__()
        self.layers = clones(EncoderLayer(d_model, num_heads, d_ff, dropout), num_layers)

    def forward(self, x, src_mask=None):
        # 逐层前向：上一层的输出当作下一层的输入，同一个 src_mask 贯穿所有层。
        for layer in self.layers:
            x = layer(x, src_mask)
        return x  # memory: (B, S, d_model)，交给解码器的交叉注意力用


if __name__ == "__main__":
    torch.manual_seed(0)
    B, S, d_model = 2, 7, 32
    enc = Encoder(d_model, num_heads=4, d_ff=128, num_layers=3, dropout=0.0)
    x = torch.randn(B, S, d_model)   # 假装这是 m01 的输出（已含词嵌入+位置编码）
    memory = enc(x)
    print("编码器输入  :", tuple(x.shape))        # (2, 7, 32)
    print("memory 输出 :", tuple(memory.shape))   # (2, 7, 32) —— 形状不变，但已是带上下文的表示
