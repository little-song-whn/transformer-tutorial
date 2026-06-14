# Transformer 从零实现 · 代码教程（经典版）

逐模块、可运行地实现《Attention is All You Need》(Vaswani et al., 2017) 的完整
Encoder–Decoder Transformer。**代码为主**：每个文件聚焦一个模块，都能单独运行看
张量形状；最后用一个**复制任务**端到端跑通「训练 → 自回归解码」。

## 环境

仅依赖 PyTorch (>=2.0)。你的 `dqn` 环境已装好 torch 2.5.1，可直接用；
若想用别的环境：`pip install torch`。

```bash
conda activate dqn      # 已含 torch 2.5.1（PPTX 环境没装 torch）
```

> **Windows 控制台中文乱码/报错**：本项目注释与打印含中文，GBK 控制台直接
> `conda run` 可能因编码报 `UnicodeEncodeError`。运行前设一下 UTF-8 即可：
> ```bash
> set PYTHONUTF8=1            # cmd
> $env:PYTHONUTF8=1          # PowerShell
> python m09_train_copy_task.py
> ```

## 文件 / 阅读顺序

按编号顺序读，每个文件都能 `python mXX_xxx.py` 单独运行（会打印 shape 或演示）。
后面的文件 `import` 前面的，所以**请在本目录下运行**。

| 文件 | 模块 | 核心内容 | 关键类 / 函数 |
|---|---|---|---|
| `m01_embeddings.py` | 输入表示 | 词嵌入、正弦位置编码、置换等变 | `TokenEmbedding`, `PositionalEncoding` |
| `m02_attention.py` | 注意力核心 | 缩放点积注意力、为何 ÷√d_k、mask | `scaled_dot_product_attention` |
| `m03_multihead_attention.py` | 多头注意力 | 子空间投影、切头/拼头 | `MultiHeadAttention` |
| `m04_feedforward.py` | 组件 | FFN、残差、LayerNorm (post-norm) | `PositionwiseFeedForward`, `AddNorm` |
| `m05_encoder.py` | 编码器 | EncoderLayer 两子层、堆 N 层 | `EncoderLayer`, `Encoder` |
| `m06_masks.py` | 掩码 | padding mask + 因果 mask | `make_pad_mask`, `make_tgt_mask` |
| `m07_decoder.py` | 解码器 | 掩码自注意力 + 交叉注意力 | `DecoderLayer`, `Decoder` |
| `m08_transformer.py` | 完整组装 | Encoder+Decoder+输出层、初始化 | `Transformer`, `Generator` |
| `m09_train_copy_task.py` | 端到端 | teacher forcing 训练 + 贪心解码 | `run_epoch`, `greedy_decode` |

先快速看到效果，可直接跑：

```bash
python m09_train_copy_task.py
# 几秒内 loss 从 ~2.4 降到 <0.1，最后能把输入序列原样复制出来
```

## 整体数据流与张量形状速查

```
src (B,S) ──src_embed──▶ (B,S,d) ──Encoder──▶ memory (B,S,d)
                                                   │ (作为 cross-attn 的 K,V)
tgt (B,T) ──tgt_embed──▶ (B,T,d) ──Decoder(memory)──▶ (B,T,d) ──Generator──▶ (B,T,V)

注意力分数张量：(B, num_heads, Lq, Lk)
  - 编码器自注意力 / 解码器掩码自注意力：Lq=Lk
  - 交叉注意力：Lq=T(目标长度), Lk=S(源长度)
```

记号：`B`=batch，`S`=源序列长，`T`=目标序列长，`d`=d_model，`V`=词表大小，`h`=头数。

## 原论文超参数（base model）

| 参数 | 值 |
|---|---|
| d_model | 512 |
| num_heads (h) | 8（每头 d_k = 64） |
| d_ff | 2048（= 4×d_model） |
| num_layers (N) | 6（编码器、解码器各 6 层） |
| dropout | 0.1 |
| 优化器 | Adam, β=(0.9, 0.98), ε=1e-9 |
| 学习率 | warmup + 反平方根衰减 |
| 正则 | label smoothing ε=0.1 |

> 本教程的 `m09` 为了几秒收敛用了更小的配置 (d_model=64, h=4, N=2)。
> 想还原论文规模，把 `Transformer(...)` 的参数改成上表即可。

## 与现代变体的差异（备注，本教程不展开）

| 维度 | 经典 (本教程) | 现代常见做法 |
|---|---|---|
| 归一化位置 | post-norm `LN(x+Sublayer(x))` | pre-norm `x+Sublayer(LN(x))`，更易堆深 |
| 位置编码 | 正弦绝对位置 | RoPE / ALiBi 等相对位置 |
| FFN 激活 | ReLU | GELU / SwiGLU |
| 结构 | Encoder–Decoder | 多数 LLM 为 Decoder-only |

## 学习建议

0. 先看 [`图解Transformer.md`](图解Transformer.md)：用 ASCII 图把数据流、注意力矩阵、
   多头切分、两种掩码、teacher forcing、自回归解码都画了出来，建立全局观后再读代码。
1. 按 `m01 → m09` 顺序读，每个文件先跑一遍看打印的 shape，再读代码与注释。
2. 重点吃透 `m02`（注意力）与 `m06`（掩码）——这是最容易“看懂了但没真懂”的两块。
3. 动手实验：改 `num_heads`、`num_layers`、关掉位置编码看 `m09` 还能不能学会复制。
4. 学有余力，把 `m09` 的复制任务改成「反转序列」或「排序」，看模型能否学会。
```
