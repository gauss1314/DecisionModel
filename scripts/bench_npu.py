"""阶段 0 的算力体检：先量清楚固定 shape 与变长 shape 的 MFU 差距。

为什么先做这个：实施方案第八节里所有关于训练时长的估算，都挂在一个
没核实的数字上——你这 8 张 910B 上的真实 MFU。华为自己的 TurboGR 论文
(arXiv 2605.13433) 报告中小模型因 padding 冗余 MFU 掉到 10% 以下，
而固定 shape 能到 50% 以上。这两个数字的差距，就是你在数据管线上该投
多少工程的依据。半天能跑完，别跳过。

用法（单卡先跑通，再上 torchrun）：
    python scripts/bench_npu.py --d-model 512 --layers 12 --ctx 2048 --batch 8
    python scripts/bench_npu.py --variable-length --min-len 64   # 变长对照

输出：step 时间、tokens/s、MFU、以及固定与变长的比值。
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

try:  # 在非昇腾机器上也能 import，便于本地检查代码
    import torch_npu  # noqa: F401
    HAS_NPU = True
except ImportError:
    HAS_NPU = False

# 910B BF16 峰值，厂商口径（evokernel 规格页），不是实测。
# 换硬件或换精度时改这里。
PEAK_FLOPS = 320e12


class Block(nn.Module):
    def __init__(self, d: int, nhead: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask=None):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, key_padding_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class Toy(nn.Module):
    """结构按实施方案 2.4 的 M 档：semantic ID 小词表 + 普通 Transformer。"""

    def __init__(self, vocab: int, d: int, nhead: int, layers: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, nhead) for _ in range(layers)])
        self.out = nn.Linear(d, vocab)

    def forward(self, ids, mask=None):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.out(x)


def make_batch(bs, ctx, vocab, device, variable: bool, min_len: int, gen):
    ids = torch.randint(0, vocab, (bs, ctx), device=device, generator=gen)
    if not variable:
        return ids, None, bs * ctx
    lens = torch.randint(min_len, ctx + 1, (bs,), device=device, generator=gen)
    pos = torch.arange(ctx, device=device).unsqueeze(0)
    mask = pos >= lens.unsqueeze(1)          # True 的位置是 padding
    return ids, mask, int(lens.sum().item())  # 真实 token 数，不含 padding


def bench(args) -> dict:
    device = torch.device("npu:0" if HAS_NPU else "cpu")
    sync = torch.npu.synchronize if HAS_NPU else (lambda: None)
    gen = torch.Generator(device=device).manual_seed(0)

    model = Toy(args.vocab, args.d_model, args.nhead, args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    real_tokens = 0
    t0 = 0.0
    for i in range(args.warmup + args.iters):
        if i == args.warmup:
            sync()
            t0, real_tokens = time.perf_counter(), 0
        ids, mask, n_real = make_batch(
            args.batch, args.ctx, args.vocab, device, args.variable_length,
            args.min_len, gen)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(ids, mask)
            loss = loss_fn(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i >= args.warmup:
            real_tokens += n_real
    sync()

    elapsed = time.perf_counter() - t0
    step_time = elapsed / args.iters
    padded_tokens = args.batch * args.ctx * args.iters
    # 6*N*T 是 Transformer 前向加反向的标准估算（忽略注意力的二次项）
    mfu_padded = 6 * n_params * padded_tokens / elapsed / PEAK_FLOPS
    mfu_real = 6 * n_params * real_tokens / elapsed / PEAK_FLOPS
    return {
        "device": device.type,
        "variable_length": args.variable_length,
        "params_m": round(n_params / 1e6, 2),
        "step_time_s": round(step_time, 4),
        "tokens_per_s_real": round(real_tokens / elapsed),
        "padding_waste": round(1 - real_tokens / padded_tokens, 3),
        "mfu_padded": round(mfu_padded, 4),
        "mfu_real": round(mfu_real, 4),
        "peak_flops_assumed": PEAK_FLOPS,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--variable-length", action="store_true")
    ap.add_argument("--min-len", type=int, default=64)
    ap.add_argument("--profile", action="store_true",
                    help="同时导出算子级耗时到 ./prof，看矩阵类算子占比")
    args = ap.parse_args()

    if not HAS_NPU:
        print("[warn] 没有 torch_npu，退回 CPU：数字只能验证脚本能跑，"
              "不能当算力结论。")

    if args.profile and HAS_NPU:
        with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./prof")):
            res = bench(args)
    else:
        res = bench(args)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if HAS_NPU:
        print("\n判定（实施方案 8.5）：固定 shape 的 mfu_padded 要 ≥ 0.25，"
              "矩阵类算子占比 > 40%，step 时间抖动 < 10%。"
              "达不到就先解决环境，别往下走模型。")


if __name__ == "__main__":
    main()
