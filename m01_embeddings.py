"""
模块 01 · 输入表示：词嵌入 (Token Embedding) + 位置编码 (Positional Encoding)
================================================================================
【这一步在整个 Transformer 里的位置】
神经网络只会算数（浮点向量的加减乘），不认识 "猫"、"the" 这种符号。
所以送进模型之前，必须先把每个 token（词/子词/字符）变成一串浮点数（向量）。
这一模块就干两件事：

  token IDs ──Embedding×√d_model──▶ 词向量 ──+ PositionalEncoding──▶ 带位置的输入
   (B, L)                          (B,L,d)                          (B, L, d)

  · B = batch size（一次处理几个句子）
  · L = sequence length（每个句子有几个 token）
  · d = d_model（每个 token 用多少维向量表示，论文里是 512）

【为什么需要这两样东西，缺一不可】
  1) 词嵌入(Embedding)：把离散的整数 ID（比如 "猫"=37）查表换成一个可学习的向量。
     这张表是模型参数，训练中会被梯度更新，让语义相近的词向量也相近。

  2) 位置编码(Positional Encoding)：Transformer 的核心——自注意力(self-attention)——
     是“置换等变 (permutation-equivariant)”的：你把输入 token 的顺序打乱，
     它的输出也只会跟着同样打乱，**它根本分不清谁在前谁在后**，把句子当成一袋无序的词。
     可是 "狗咬人" 和 "人咬狗" 意思天差地别！所以必须人为地把“位置信息”注入进去。

【两个容易被忽略的细节】
  · Embedding 要乘 √d_model —— 这步常被误解成“放大”，其实是“补偿”，前提要讲清：
      词向量在初始化时被刻意设得很小（Xavier 初始化下，每个分量 std ≈ 1/√d，
      这样整个向量的 L2 范数 ≈ 1）。但每个分量太小(~0.04)，直接和取值 ±1 的
      位置编码相加，会被位置编码淹没。乘上 √d_model 恰好抵消这个 1/√d 的缩小：
          每分量 std ≈ (1/√d) × √d = 1   →   回到和位置编码 [-1,1] 同一量级。
      于是两者相加时谁都不盖过谁，词义和位置信息都保得住。
      ⚠ 注意：这个“量级相当”的结论依赖“小初始化”。若用 PyTorch 默认的 N(0,1)
        初始化（分量 std≈1），乘 √d 反而会让词向量比位置编码大 √d 倍（d=512 时约 22 倍）。
        本教程 m08 的 _reset_parameters 对所有权重做了 Xavier 初始化，前提才成立。
      （论文另一动机：embedding 常与输出 softmax 投影做权重共享 weight tying，
        √d 也让输入/输出两侧的数值尺度都合理；但“尺度匹配”是最该先抓住的直觉。）
  · 位置编码是“加”上去的，不是“拼接”的——不增加维度，直接叠加在每个词向量上。

运行：python m01_embeddings.py
"""
import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    词嵌入层：把整数 token ID 查表换成 d_model 维向量，再乘以 sqrt(d_model)。

    nn.Embedding 本质就是一个形状为 (vocab_size, d_model) 的可学习矩阵（查找表）：
    第 i 行就是 ID 为 i 的 token 对应的向量。forward 时按 ID 取出对应行即可，
    它比 one-hot 再乘矩阵高效得多，但数学上完全等价。
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        # vocab_size：词表大小（一共有多少个不同的 token）
        # d_model   ：每个 token 的向量维度
        self.embed = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入 x: (B, L)，里面是 int64 的 token ID
        # self.embed(x) 自动对每个 ID 查表 → (B, L, d_model)
        # 再乘 √d_model：补偿“小初始化”(std≈1/√d) 的缩小，把分量量级抬回 O(1)，
        # 与位置编码 [-1,1] 相称（详见文件头说明）。这是论文 3.4 节明确要求的。
        return self.embed(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    正弦位置编码 (Sinusoidal Positional Encoding)。

    思路：给位置 pos、维度 i，按下式算一个固定的数（不需要学习）：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))   # 偶数维用 sin
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))   # 奇数维用 cos

    直觉：每一维都是一个不同频率的正弦/余弦波。
      · 低维 i（频率高、波长短）→ 数值随 pos 变化很快，能区分相邻位置；
      · 高维 i（频率低、波长长）→ 数值随 pos 变化很慢，能表达大尺度的远近。
      把不同频率叠在一起，就像一个“连续版的二进制计数器”：用一组波的组合
      给每个位置一个独一无二的“指纹”。

    --------------------------------------------------------------------
    【这个“复杂公式”为什么长这样？三件事各有目的，不是为复杂而复杂】
      ① 选有界函数 sin/cos：取值恒在 [-1,1]，不管 pos 是 5 还是 5 万都一样温和，
         不会淹没词向量。（若直接用 PE(pos)=0,1,2,... 这种，位置值会无限增大、盖过词义。）
      ② 用“指数间隔的多个频率” 10000^(2i/d)：单独一条正弦波是周期性的，相隔一个
         周期的位置会“撞车”(编码相同)。所以用一整组从高频到低频的波，d 维合起来
         给每个位置唯一指纹。频率取几何级数(指数间隔)是为了“多尺度覆盖”——高频维
         辨相邻、低频维辨远近，正如二进制里个位跳变最快、高位最慢。
      ③ 指数里的 2i/d 把指数从 0 平滑扫到约 1，使波长范围固定在 2π ~ 2π·10000，
         与 d_model 大小无关；base=10000 决定“最长的波”有多长(可编码的最大位置尺度)。

    【为什么 sin 和 cos 都要？只用一个不行——两个理由】
      把每一对维度 (sin(pos·ω), cos(pos·ω)) 看成单位圆上的一个点(相位=pos·ω)：
      理由1（消歧义）：只用 sin 会有 sin(θ)=sin(π−θ)，两个不同位置给出相同值，分不清；
                     (sin,cos) 成对才能唯一锁定圆上方向（如同时钟指针需要 x,y 两个坐标）。
      理由2（最关键，也是论文的真正动机）：成对才能让“位移=固定旋转”。由和角公式，
                     对任意固定位移 k：
                         [ sin((pos+k)ω) ]   [ cos(kω)   sin(kω) ][ sin(pos·ω) ]
                         [ cos((pos+k)ω) ] = [ -sin(kω)  cos(kω) ][ cos(pos·ω) ]
                     右边那个旋转矩阵 R(kω) 只依赖 k、与 pos 无关。这就是“相对位置=
                     线性变换”：模型因此能轻松学“往后数 k 个”，且能外推到更长序列。
                     注意右边同时用到 sin 和 cos，缺一个就写不成这个与 pos 无关的旋转。
                     (后来的 RoPE 把这个旋转性质用到极致：不再相加，而是直接旋转 Q/K。)
      补充：不是“sin 一套+cos 一套=双倍维度”，而是 d 维分成 d/2 对，每对共享一个频率 ω_i，
           一个放 sin、一个放 cos。

    一句话：相比“直接学一张位置向量表”，正弦编码的两大好处是
      ① 相对位置可由固定旋转(线性变换)表达，易学相对关系；
      ② 对任意 pos 都有定义，能外推到训练没见过的更长序列。
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        # dropout：训练时随机把一部分元素置 0，缓解过拟合（推理时自动关闭）。
        self.dropout = nn.Dropout(dropout)

        # ---- 预先把所有位置(0..max_len-1)的编码一次性算好，存成一张表 ----
        pe = torch.zeros(max_len, d_model)                              # (max_len, d_model)，先全 0

        # pos：位置索引列向量 [[0],[1],[2],...]，unsqueeze(1) 把 (max_len,) 变成 (max_len,1)，
        #      方便后面和 div_term 做广播相乘。
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # div_term = 1 / 10000^(2i/d_model)，即上面公式里分母的倒数（频率项）。
        # 直接算 10000^(...) 容易数值溢出，所以用恒等式 a^b = exp(b·ln a) 改写：
        #   1 / 10000^(2i/d) = exp( 2i · (-ln(10000)/d) )
        # torch.arange(0, d_model, 2) 取的就是 0,2,4,... 这些“2i”。
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )                                                              # (d_model/2,)

        # pos * div_term 通过广播得到 (max_len, d_model/2) 的矩阵：第(p,i)项 = p·freq_i
        pe[:, 0::2] = torch.sin(pos * div_term)   # 列 0,2,4,... 用 sin（偶数维）
        pe[:, 1::2] = torch.cos(pos * div_term)   # 列 1,3,5,... 用 cos（奇数维）

        # 在最前面加一个 batch 维，方便后面和 (B, L, d) 的输入直接相加（广播）。
        pe = pe.unsqueeze(0)                                           # (1, max_len, d_model)

        # register_buffer：把 pe 登记为“缓冲区”而非参数。
        #   · 它不会被优化器更新（位置编码是固定公式，无需学习）；
        #   · 但会随 model.to(device) 一起搬到 GPU，也会被存进 checkpoint。
        #   如果只是 self.pe = pe，则不会自动搬设备，容易踩坑。
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)，是上一层词嵌入的输出。
        # self.pe[:, :x.size(1)] 取出前 L 个位置的编码 (1, L, d_model)，
        # 与 x 相加时第 0 维 (1 vs B) 自动广播 → 每个句子都加上同一套位置编码。
        # 注意是“逐元素相加”，不改变维度。
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


if __name__ == "__main__":
    # ---- 这段只在直接运行本文件时执行，用来肉眼验证形状和原理 ----
    torch.manual_seed(0)            # 固定随机种子，保证每次结果可复现
    B, L, V, d_model = 2, 5, 100, 16
    tok = TokenEmbedding(V, d_model)
    pos = PositionalEncoding(d_model, dropout=0.0)   # 关掉 dropout 便于观察

    ids = torch.randint(0, V, (B, L))   # 随机造 2 个长度 5 的句子（token ID）
    emb = tok(ids)                      # 查表 + 放大 → (B, L, d)
    out = pos(emb)                      # 叠加位置编码 → (B, L, d)

    print("token ids     :", tuple(ids.shape))     # (2, 5)
    print("after embed   :", tuple(emb.shape))      # (2, 5, 16)
    print("after pos enc :", tuple(out.shape))      # (2, 5, 16) —— 维度不变，只是注入了位置信息

    # 直观验证“位置编码确实打破了置换等变”：
    #   把每个句子的前两个词向量互换，再加位置编码；
    #   如果位置信息没起作用，结果应该等于“先加位置编码再互换”。
    #   实际上不相等（同样的词放在不同位置，编码后不同）→ 证明位置信息已注入。
    swapped = emb.clone()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]
    same = torch.allclose(pos(swapped)[:, [1, 0]], out[:, [0, 1]])
    print("交换位置后再编码 == 直接交换编码结果?", same, "(False 才对，说明位置信息已注入)")
