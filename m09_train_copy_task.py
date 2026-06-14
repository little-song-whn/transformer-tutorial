"""
模块 09 · 端到端训练 Demo：复制任务 (copy task)
================================================================================
【任务】输入一串随机整数，让 Transformer 原样复制输出（输入 [1,3,5,2] → 输出 [1,3,5,2]）。
这是验证整套实现是否正确的“Hello World”：足够简单（几秒就能收敛到 loss<0.1），
又完整用到了编码器、解码器、两种掩码、teacher forcing 训练、自回归解码——全流程跑通。

------------------------------------------------------------
【训练范式：teacher forcing（教师强制）】
解码器是自回归的：生成第 i 个词要依赖前面已生成的词。但若训练时也一步步用“模型自己
上一步的预测”当输入，早期预测全是错的，误差会滚雪球，训练极慢。
teacher forcing 的做法：训练时干脆用“真值的前缀”当解码器输入（而不是模型自己的预测），
这样每个位置都在“给定正确前文”的条件下学预测下一个词，且能一次并行算出所有位置的 loss。

  目标真值     tgt        = [1, a, b, c, d]
  解码器输入   tgt_input  = [1, a, b, c]      # 去掉最后一个，作为“已知前缀”（右移一位）
  期望输出     tgt_output =    [a, b, c, d]   # 去掉第一个，作为“要预测的下一个”
  对齐关系：看着 tgt_input 的前 i 个，预测 tgt_output 的第 i 个。
  (因果掩码保证位置 i 看不到 i 之后的真值，所以这不是作弊。)

------------------------------------------------------------
【推理范式：自回归贪心解码 (greedy autoregressive decoding)】
推理时没有真值可喂，只能从起始符 <start>(=1) 开始，每一步：
  把“目前已生成的序列”喂进解码器 → 取最后一个位置预测的概率 → 选概率最大的词(argmax)
  → 接到序列末尾 → 重复。这就是“一个词一个词往外蹦”。

运行：python m09_train_copy_task.py
（Windows 中文控制台若报编码错，先 set PYTHONUTF8=1 / $env:PYTHONUTF8=1）
"""
import torch
import torch.nn as nn
from m08_transformer import Transformer
from m06_masks import make_pad_mask, make_tgt_mask


def data_gen(vocab, batch_size, num_batches, seq_len=10, device="cpu"):
    """
    随机造数据。每个样本是长 seq_len 的随机整数序列：
      · 首位固定为 1，当作起始符 <start>；
      · 其余取值 [2, vocab)，刻意避开 0(=pad) 和 1(=start)，避免和特殊符号混淆。
    复制任务里“输入=输出”，所以 yield 的 (src, tgt) 是同一份数据的两个副本。
    用 yield 写成生成器：一批批吐出数据，不必一次性占满内存。
    """
    for _ in range(num_batches):
        data = torch.randint(2, vocab, (batch_size, seq_len), device=device)
        data[:, 0] = 1
        yield data, data.clone()


def run_epoch(model, optimizer, criterion, vocab, device, num_batches=20, batch_size=32):
    """跑一个 epoch（若干个 batch）的训练，返回平均每 token 的 loss。"""
    model.train()   # 训练模式：开启 dropout 等
    total_loss, total_tokens = 0.0, 0
    for src, tgt in data_gen(vocab, batch_size, num_batches, device=device):
        # teacher forcing：把目标切成“输入前缀”和“期望输出”（错位一位）
        tgt_input = tgt[:, :-1]      # 喂给解码器：[1, a, b, c]
        tgt_output = tgt[:, 1:]      # 期望预测：     [a, b, c, d]

        # 造掩码：源端只需挡 pad；目标端要挡 pad + 未来
        src_mask = make_pad_mask(src, pad_idx=0)
        tgt_mask = make_tgt_mask(tgt_input, pad_idx=0)

        # 前向：得到每个位置的下一个词对数概率分布 (B, L-1, V)
        logp = model(src, tgt_input, src_mask, tgt_mask)

        # 算 loss。criterion=NLLLoss 要求输入形状 (N, V)、目标 (N,)，
        # 所以把前两维 (B, L-1) 摊平成一长串 token：
        #   logp.reshape(-1, V)        : (B·(L-1), V)
        #   tgt_output.reshape(-1)     : (B·(L-1),)
        # NLLLoss 对每个 token 取“正确词那一项的 -log 概率”，再平均。
        loss = criterion(logp.reshape(-1, logp.size(-1)), tgt_output.reshape(-1))

        # 标准三步走：清梯度 → 反向传播算梯度 → 优化器更新参数
        optimizer.zero_grad()   # 不清零的话梯度会累加（PyTorch 默认累加）
        loss.backward()         # 自动求导，把梯度填到每个参数的 .grad
        optimizer.step()        # 按梯度更新参数

        # 按 token 数加权累计，便于算“平均每 token loss”（不同 batch token 数若不同也公平）
        ntok = tgt_output.numel()
        total_loss += loss.item() * ntok
        total_tokens += ntok
    return total_loss / total_tokens


@torch.no_grad()   # 推理不需要梯度，关掉省显存、加速
def greedy_decode(model, src, max_len, start_symbol=1, device="cpu"):
    """
    自回归贪心解码。
    关键优化：编码器对源句只跑一次得到 memory，之后每一步解码都复用它。
    """
    model.eval()   # 评估模式：关闭 dropout，保证输出确定
    src_mask = make_pad_mask(src, pad_idx=0)
    memory = model.encode(src, src_mask)   # 源句编码一次，循环里反复用

    # ys：到目前为止已生成的序列，初始只有一个起始符 <start>。形状 (B, 1)。
    ys = torch.full((src.size(0), 1), start_symbol, dtype=torch.long, device=device)
    for _ in range(max_len - 1):           # 已有 1 个起始符，再生成 max_len-1 个
        tgt_mask = make_tgt_mask(ys, pad_idx=0)        # 对当前已生成序列造因果掩码
        out = model.decode(ys, memory, src_mask, tgt_mask)  # (B, 当前长度, d_model)
        logp = model.generator(out[:, -1])             # 只取最后一个位置的预测 → (B, V)
        next_word = logp.argmax(dim=-1, keepdim=True)  # 贪心：选概率最大的词 (B, 1)
        ys = torch.cat([ys, next_word], dim=1)         # 接到序列末尾，长度 +1
    return ys


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab, seq_len = 11, 10   # 词表 11（含 0=pad,1=start，内容词 2..10），序列长 10

    # 小模型即可学会复制：2 层、d_model=64、4 头
    model = Transformer(vocab, vocab, d_model=64, num_heads=4,
                        d_ff=128, num_layers=2, dropout=0.1).to(device)
    criterion = nn.NLLLoss()  # 配合 Generator 的 log_softmax，等价于交叉熵
    # Adam 优化器，betas/eps 用论文的设定（β2=0.98 在 Transformer 上比默认 0.999 更稳）
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)

    print(f"device = {device} | 参数量 = {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 40)
    for epoch in range(1, 21):
        loss = run_epoch(model, optimizer, criterion, vocab, device)
        if epoch == 1 or epoch % 2 == 0:
            print(f"epoch {epoch:2d} | loss {loss:.4f}")   # 应能看到 loss 持续下降

    # ---- 训练完，用一条没见过的序列测试是否真学会“复制” ----
    print("-" * 40)
    test_src = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9, 10, 9]], device=device)
    pred = greedy_decode(model, test_src, max_len=seq_len, device=device)
    print("输入:", test_src.tolist()[0])
    print("输出:", pred.tolist()[0])
    print("复制正确?", test_src.tolist()[0] == pred.tolist()[0])


if __name__ == "__main__":
    main()
