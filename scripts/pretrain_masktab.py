"""P1.5：在宽表上做掩码预训练，再做联合微调（MaskTab 式）。

为什么有这一级：上一级 P1 只是把 16 周宽表换个形状喂给 Transformer，
它能学到的仍然只是有标签的那部分用户。P1.5 先在“所有在网用户”的宽表上
做无监督的掩码重建，让模型先学字段之间、周与周之间的结构，再在有标签的
样本上微调。它只用现有宽表，不需要事件级数据，所以排在 P2 之前。
依据见 research/2026-12-12-comprehensive-update.md 第三节（MaskTab，
arXiv 2605.11408）。

做法（和 MaskTab 对齐的部分）：
- 每个字段一个 token。数值先按分位数分箱（只用预训练池拟合），每个
  “字段 × 分箱”有自己的 embedding，再加字段 embedding。
- 两个特殊 token：缺失 token（本来就没有这个值）和掩码 token（被遮住了）。
  消融里单项收益最大的就是缺失 token，所以缺失值一律保留，不填 0。
- 掩码重建：被遮住的位置预测原来的分箱（“缺失”也是一个可预测的类，
  因为某周有没有数据本身就是信号）。除了随机遮单个字段，还会整周遮住，
  否则模型靠同一周的其它字段就能猜出来。
- 微调是双路：离网分类和掩码重建共享同一个主干，一起训。

没做的部分：MaskTab 的重建头是混合专家，这里用每个字段一个线性头；
蒸馏回小模型属于 P4，见实施方案第七节。

用法（VK-LSVD，接在 build_vk_lsvd_folds.py 之后）：

    # 1) 拟合分箱并把宽表转成 uint8 token，写成可内存映射的 .npy
    python scripts/pretrain_masktab.py prepare \\
        --fit-on /data/work/folds_pool/fold_A.parquet /data/work/folds_pool/fold_B.parquet \\
        --tables /data/work/folds_pool/fold_A.parquet /data/work/folds_pool/fold_B.parquet \\
                 /data/work/folds/fold_C.parquet \\
        --out-dir /data/work/p15

    # 2) 无监督预训练（只用特征，不看标签）
    python scripts/pretrain_masktab.py pretrain --work-dir /data/work/p15 \\
        --tables fold_A fold_B --epochs 10

    # 3) 联合微调，并和随机初始化对照；--gbdt-preds 给了就算 bootstrap 差值
    python scripts/pretrain_masktab.py finetune --work-dir /data/work/p15 \\
        --table fold_C --label y_dormant --init /data/work/p15/pretrain.pt
    python scripts/pretrain_masktab.py finetune --work-dir /data/work/p15 \\
        --table fold_C --label y_dormant            # 从零，对照组

    # 4) 线性探针：冻住主干，只训逻辑回归，单看预训练学到了多少
    python scripts/pretrain_masktab.py probe --work-dir /data/work/p15 \\
        --table fold_C --label y_dormant --init /data/work/p15/pretrain.pt

    # 自检：合成数据上把四步跑一遍，CPU 上一两分钟
    python scripts/pretrain_masktab.py selftest

8 卡：`torchrun --nproc_per_node 8 scripts/pretrain_masktab.py pretrain ...`。
每行 token 数固定等于字段数，shape 天然是静态的，昇腾上不用分桶。

防泄露：给测试折做预训练时，预训练池里的宽表，观察期都不能晚于测试折
的观察期末尾。测试折自己的特征可以进预训练池（打分时本来就有，标签不
看），但分箱只用 --fit-on 指定的表拟合。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import bootstrap_delta, evaluate  # noqa: E402

MAIN_METRIC = "lift@5%"
NON_FEATURES = {"user_id", "y_dormant", "y_decay", "imp_total"}
LABELS = ("y_dormant", "y_decay")
WEEK_RE = re.compile(r"_w(\d+)$")


# ---------------------------------------------------------------- 分箱 / token

class Binner:
    """按字段做分位数分箱。token 0..n_bins-1 是取值，n_bins 是缺失。

    分箱边界只用预训练池拟合，测试折只做 transform。取值种类少的字段
    （标志位、计数）会自动合并重复边界，箱数少于 n_bins。
    """

    def __init__(self, n_bins: int = 32):
        assert n_bins <= 250, "token 用 uint8 存，箱数不能超过 250"
        self.n_bins = n_bins
        self.features: list[str] = []
        self.edges: list[np.ndarray] = []

    @property
    def missing(self) -> int:
        return self.n_bins

    def fit(self, x: np.ndarray, features: list[str]) -> "Binner":
        self.features = list(features)
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = []
        for j in range(x.shape[1]):
            col = x[:, j]
            col = col[~np.isnan(col)]
            if col.size == 0:
                self.edges.append(np.empty(0))
                continue
            self.edges.append(np.unique(np.quantile(col, qs)))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(x.shape, dtype=np.uint8)
        for j, e in enumerate(self.edges):
            col = x[:, j]
            tok = np.searchsorted(e, col, side="right").astype(np.int64)
            tok[np.isnan(col)] = self.missing
            out[:, j] = tok
        return out

    def to_json(self) -> dict:
        return {"n_bins": self.n_bins, "features": self.features,
                "edges": [e.tolist() for e in self.edges]}

    @classmethod
    def from_json(cls, d: dict) -> "Binner":
        b = cls(d["n_bins"])
        b.features = d["features"]
        b.edges = [np.asarray(e, dtype=np.float64) for e in d["edges"]]
        return b


def read_table(path: Path, features: list[str] | None = None):
    import polars as pl
    df = pl.read_parquet(path)
    feats = features or [c for c in df.columns if c not in NON_FEATURES]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        sys.exit(f"{path} 缺少字段 {missing[:5]} 等 {len(missing)} 个，"
                 "预训练池和微调表的列必须一致")
    x = df.select(feats).cast({c: pl.Float64 for c in feats}).to_numpy()
    labels = {k: df[k].to_numpy().astype(np.int8) for k in LABELS if k in df.columns}
    ids = df["user_id"].to_numpy() if "user_id" in df.columns else np.arange(len(df))
    return x, feats, labels, ids


def week_groups(features: list[str]) -> np.ndarray:
    """每个字段属于哪一周（字段名以 _wNN 结尾）；不带周的字段归到 -1。"""
    g = []
    for f in features:
        m = WEEK_RE.search(f)
        g.append(int(m.group(1)) if m else -1)
    return np.asarray(g, dtype=np.int64)


def cmd_prepare(args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xs, feats = [], None
    for p in args.fit_on:
        x, f, _, _ = read_table(Path(p), feats)
        feats = feats or f
        xs.append(x)
    fit_x = np.concatenate(xs)
    if args.fit_rows and len(fit_x) > args.fit_rows:
        idx = np.random.default_rng(0).choice(len(fit_x), args.fit_rows, replace=False)
        fit_x = fit_x[idx]
    binner = Binner(args.n_bins).fit(fit_x, feats)
    (out / "binner.json").write_text(json.dumps(binner.to_json()))
    print(f"分箱：{len(feats)} 个字段，用 {len(fit_x):,} 行拟合")

    summary = {}
    for p in args.tables:
        p = Path(p)
        x, _, labels, ids = read_table(p, feats)
        tok = binner.transform(x)
        name = p.stem
        np.save(out / f"{name}.tokens.npy", tok)
        np.save(out / f"{name}.ids.npy", ids)
        for k, v in labels.items():
            np.save(out / f"{name}.{k}.npy", v)
        summary[name] = {"rows": len(tok), "missing_share":
                         round(float((tok == binner.missing).mean()), 4),
                         "labels": sorted(labels)}
        print(f"{name}: {len(tok):,} 行，缺失占比 {summary[name]['missing_share']:.1%}")
    (out / "tables.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- 模型

def build_model(n_features: int, n_bins: int, d: int, layers: int, heads: int,
                dropout: float):
    import torch
    from torch import nn

    class MaskTab(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_features, self.n_bins = n_features, n_bins
            self.n_vals = n_bins + 1                  # 取值 + 缺失
            self.mask_id = n_bins + 1
            # 每个“字段 × token”一行：取值箱、缺失、掩码
            self.value_emb = nn.Embedding(n_features * (n_bins + 2), d)
            self.field_emb = nn.Parameter(torch.randn(n_features, d) * 0.02)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout,
                                               batch_first=True, norm_first=True,
                                               activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, layers,
                                                 enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            # 重建头：每个字段一个线性层，预测 n_bins+1 类（含“缺失”）
            self.rec_w = nn.Parameter(torch.randn(n_features, d, self.n_vals) * 0.02)
            self.rec_b = nn.Parameter(torch.zeros(n_features, self.n_vals))
            self.cls_head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                          nn.Dropout(dropout), nn.Linear(d, 1))
            offs = torch.arange(n_features) * (n_bins + 2)
            self.register_buffer("offsets", offs, persistent=False)

        def encode(self, tok):
            h = self.value_emb(tok.long() + self.offsets) + self.field_emb
            h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)
            return self.norm(self.encoder(h))

        def forward(self, tok):
            h = self.encode(tok)
            rec = torch.einsum("bfd,fdk->bfk", h[:, 1:], self.rec_w) + self.rec_b
            return h[:, 0], rec, self.cls_head(h[:, 0]).squeeze(-1)

    return MaskTab()


def apply_mask(tok, groups, mask_id: int, rate: float, week_prob: float, gen):
    """随机遮字段，再以 week_prob 的概率把每行的某一整周遮住。"""
    import torch
    b, f = tok.shape
    m = torch.rand(b, f, generator=gen, device=tok.device) < rate
    weeks = torch.unique(groups[groups >= 0])
    if week_prob > 0 and len(weeks) > 0:
        pick = weeks[torch.randint(len(weeks), (b,), generator=gen, device=tok.device)]
        on = torch.rand(b, generator=gen, device=tok.device) < week_prob
        m |= (groups.unsqueeze(0) == pick.unsqueeze(1)) & on.unsqueeze(1)
    masked = tok.clone()
    masked[m] = mask_id
    return masked, m


# ---------------------------------------------------------------- 训练工具

def pick_device(name: str):
    import torch
    if name != "auto":
        return torch.device(name)
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return torch.device("npu", int(os.environ.get("LOCAL_RANK", 0)))
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    return torch.device("cpu")


def setup_dist(device):
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1 and not dist.is_initialized():
        backend = {"npu": "hccl", "cuda": "nccl"}.get(device.type, "gloo")
        dist.init_process_group(backend)
    rank = dist.get_rank() if world > 1 else 0
    return rank, world


def load_tokens(work: Path, name: str) -> np.ndarray:
    return np.load(work / f"{name}.tokens.npy", mmap_mode="r")


def model_args(args, binner: Binner) -> dict:
    return {"n_features": len(binner.features), "n_bins": binner.n_bins,
            "d": args.d_model, "layers": args.layers, "heads": args.heads,
            "dropout": args.dropout}


def save_ckpt(path: Path, model, margs: dict) -> None:
    import torch
    m = model.module if hasattr(model, "module") else model
    torch.save({"state": m.state_dict(), "model_args": margs}, path)


def load_ckpt(path: Path, device):
    import torch
    ck = torch.load(path, map_location="cpu")
    model = build_model(**ck["model_args"])
    model.load_state_dict(ck["state"])
    return model.to(device), ck["model_args"]


def rec_loss(rec, tok, m):
    import torch.nn.functional as F
    if not m.any():
        return rec.sum() * 0.0
    return F.cross_entropy(rec[m].float(), tok[m].long())


# ---------------------------------------------------------------- 预训练

def cmd_pretrain(args) -> None:
    import torch
    work = Path(args.work_dir)
    binner = Binner.from_json(json.loads((work / "binner.json").read_text()))
    device = pick_device(args.device)
    rank, world = setup_dist(device)
    torch.manual_seed(args.seed + rank)

    pools = [load_tokens(work, n) for n in args.tables]
    sizes = np.cumsum([0] + [len(p) for p in pools])
    total = int(sizes[-1])
    if rank == 0:
        print(f"预训练池：{total:,} 行 × {len(binner.features)} 字段，"
              f"{world} 个进程，设备 {device}")

    margs = model_args(args, binner)
    model = build_model(**margs).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type != "cpu" else None)
    groups = torch.as_tensor(week_groups(binner.features), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(total / (args.batch * world))
    sched = cosine(opt, args.warmup, steps_per_epoch * args.epochs)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + rank)
    mask_id = binner.n_bins + 1
    amp = amp_ctx(device, args.bf16)

    rng = np.random.default_rng(args.seed)
    log = []
    for ep in range(args.epochs):
        # 各进程步数必须一样，否则 DDP 会卡住：先截成 world 的整数倍
        perm = rng.permutation(total)
        perm = perm[:len(perm) // world * world][rank::world]
        model.train()
        t0, seen, run = time.perf_counter(), 0, 0.0
        for s in range(0, len(perm), args.batch):
            idx = np.sort(perm[s:s + args.batch])
            tok = torch.as_tensor(gather(pools, sizes, idx), device=device)
            masked, m = apply_mask(tok, groups, mask_id, args.mask_rate,
                                   args.week_mask_prob, gen)
            with amp:
                _, rec, logit = model(masked)
                # 分类头在预训练里不参与；乘 0 挂进图里，DDP 才不会报未用参数
                loss = rec_loss(rec, tok, m) + 0.0 * logit.float().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss) * len(idx)
            seen += len(idx)
        entry = {"epoch": ep, "rec_loss": run / max(1, seen),
                 "rows_per_s": seen / (time.perf_counter() - t0)}
        log.append(entry)
        if rank == 0:
            print(json.dumps(entry, ensure_ascii=False))
    if rank == 0:
        out = Path(args.out) if args.out else work / "pretrain.pt"
        save_ckpt(out, model, margs)
        (work / "pretrain_log.json").write_text(json.dumps(log, indent=2))
        print(f"写入 {out}")


def gather(pools, sizes, idx) -> np.ndarray:
    """从多个 memmap 里按全局下标取行。"""
    out = np.empty((len(idx), pools[0].shape[1]), dtype=np.uint8)
    which = np.searchsorted(sizes, idx, side="right") - 1
    for k in np.unique(which):
        sel = which == k
        out[sel] = pools[k][idx[sel] - sizes[k]]
    return out


def cosine(opt, warmup: int, total: int):
    import torch

    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        t = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def amp_ctx(device, bf16: bool):
    import contextlib
    import torch
    if bf16 and device.type in ("npu", "cuda"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------- 微调 / 探针

def split_users(n: int, seed: int = 0, shares=(0.6, 0.2, 0.2)):
    """和 baselines_gbdt.py 完全相同的切法，保证测试用户和 GBDT 一致。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(n * shares[0])
    b = a + int(n * shares[1])
    return idx[:a], idx[a:b], idx[b:]


def predict(model, tok: np.ndarray, device, batch: int, amp) -> tuple:
    import torch
    model.eval()
    ps, hs = [], []
    with torch.no_grad():
        for s in range(0, len(tok), batch):
            t = torch.as_tensor(np.asarray(tok[s:s + batch]), device=device)
            with amp:
                h, _, logit = model(t)
            ps.append(torch.sigmoid(logit.float()).cpu().numpy())
            hs.append(h.float().cpu().numpy())
    return np.concatenate(ps), np.concatenate(hs)


def cmd_finetune(args) -> dict:
    import torch
    import torch.nn.functional as F
    work = Path(args.work_dir)
    binner = Binner.from_json(json.loads((work / "binner.json").read_text()))
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    tok = np.asarray(load_tokens(work, args.table))
    y = np.load(work / f"{args.table}.{args.label}.npy")
    ids = np.load(work / f"{args.table}.ids.npy", allow_pickle=True)
    tr, va, te = split_users(len(y), args.seed)

    if args.init:
        model, margs = load_ckpt(Path(args.init), device)
    else:
        margs = model_args(args, binner)
        model = build_model(**margs).to(device)
    tag = "pretrained" if args.init else "scratch"
    groups = torch.as_tensor(week_groups(binner.features), device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed + 7)
    mask_id = binner.n_bins + 1
    amp = amp_ctx(device, args.bf16)

    # 主干用小学习率，头用大学习率；预训练过的主干更要小心别冲坏
    head = [p for n, p in model.named_parameters() if n.startswith("cls_head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("cls_head")]
    body_lr = args.lr * (args.body_lr_scale if args.init else 1.0)
    opt = torch.optim.AdamW([{"params": body, "lr": body_lr},
                             {"params": head, "lr": args.lr}], weight_decay=0.01)
    pos_w = torch.tensor((1 - y[tr].mean()) / max(1e-6, y[tr].mean()), device=device)
    pos_w = pos_w.clamp(max=args.max_pos_weight)

    rng = np.random.default_rng(args.seed)
    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), args.batch):
            idx = np.sort(perm[s:s + args.batch])
            t = torch.as_tensor(tok[idx], device=device)
            yt = torch.as_tensor(y[idx], device=device).float()
            with amp:
                # 双路：分类看完整输入；重建看遮过的输入
                _, _, logit = model(t)
                loss = F.binary_cross_entropy_with_logits(logit.float(), yt,
                                                          pos_weight=pos_w)
                if args.rec_weight > 0:
                    masked, m = apply_mask(t, groups, mask_id, args.mask_rate,
                                           args.week_mask_prob, gen)
                    _, rec, _ = model(masked)
                    loss = loss + args.rec_weight * rec_loss(rec, t, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p_va, _ = predict(model, tok[va], device, args.batch * 2, amp)
        score = evaluate(y[va], p_va)[MAIN_METRIC]
        log.append({"epoch": ep, f"valid_{MAIN_METRIC}": round(score, 4)})
        print(json.dumps(log[-1], ensure_ascii=False))
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    p_te, _ = predict(model, tok[te], device, args.batch * 2, amp)
    result = {"mode": f"finetune_{tag}", "table": args.table, "label": args.label,
              "rec_weight": args.rec_weight, "valid_best": round(best, 4),
              "test_metrics": {k: round(v, 5) for k, v in evaluate(y[te], p_te).items()},
              "epochs_log": log}
    result.update(compare_gbdt(args, ids[te], y[te], p_te))
    save_result(work, args, result, ids[te], p_te)
    return result


def cmd_probe(args) -> dict:
    """冻住主干，只在 CLS 表征上训逻辑回归。对照组用随机初始化的主干。"""
    from sklearn.linear_model import LogisticRegression
    import torch
    work = Path(args.work_dir)
    binner = Binner.from_json(json.loads((work / "binner.json").read_text()))
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    tok = np.asarray(load_tokens(work, args.table))
    y = np.load(work / f"{args.table}.{args.label}.npy")
    ids = np.load(work / f"{args.table}.ids.npy", allow_pickle=True)
    tr, va, te = split_users(len(y), args.seed)
    if args.init:
        model, _ = load_ckpt(Path(args.init), device)
    else:
        model = build_model(**model_args(args, binner)).to(device)
    amp = amp_ctx(device, args.bf16)
    _, h = predict(model, tok, device, args.batch * 2, amp)
    mu, sd = h[tr].mean(0), h[tr].std(0) + 1e-6
    h = (h - mu) / sd
    best, best_p = -1.0, None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        with warnings.catch_warnings():   # 新版 sklearn 把 C 改名为 alpha
            warnings.simplefilter("ignore", FutureWarning)
            clf.fit(h[tr], y[tr])
        s = evaluate(y[va], clf.predict_proba(h[va])[:, 1])[MAIN_METRIC]
        if s > best:
            best, best_p = s, clf.predict_proba(h[te])[:, 1]
    tag = "pretrained" if args.init else "random"
    result = {"mode": f"probe_{tag}", "table": args.table, "label": args.label,
              "valid_best": round(best, 4),
              "test_metrics": {k: round(v, 5) for k, v in evaluate(y[te], best_p).items()}}
    save_result(work, args, result, ids[te], best_p)
    return result


def compare_gbdt(args, ids_te, y_te, p_te) -> dict:
    """--gbdt-preds 指向 baselines_gbdt.py --preds-dir 写出的测试集打分。"""
    if not args.gbdt_preds:
        return {}
    import polars as pl
    g = pl.read_parquet(args.gbdt_preds)
    col = args.gbdt_model
    lut = dict(zip(g["user_id"].to_list(), g[col].to_list()))
    p_g = np.asarray([lut.get(u, np.nan) for u in ids_te.tolist()], dtype=np.float64)
    if np.isnan(p_g).any():
        sys.exit("GBDT 打分里缺少部分测试用户：两边的 --seed 或输入表不一致")
    out = {"vs_gbdt": {"gbdt_model": col}}
    for m in (MAIN_METRIC, "auc", "pr_auc"):
        out["vs_gbdt"][m] = bootstrap_delta(y_te, p_te, p_g, m, seed=args.seed)
    return out


def save_result(work: Path, args, result: dict, ids, p) -> None:
    import polars as pl
    name = f"{result['mode']}_{args.table}_{args.label}"
    (work / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    pl.DataFrame({"user_id": ids, "p": p}).write_parquet(work / f"{name}.preds.parquet")
    print(json.dumps({k: v for k, v in result.items() if k != "epochs_log"},
                     indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- 自检

def cmd_selftest(args) -> None:
    """合成数据：用户有一个潜在活跃度，逐周衰减；标签由末尾几周的走势决定。

    预训练池 2 万行无标签，微调只有 3000 行有标签，模拟“无标签远多于有标签”。
    只检查流程能跑通、重建损失在降；预训练是否更好只打印，不断言。
    """
    import tempfile
    import polars as pl
    rng = np.random.default_rng(0)

    def make(n: int, weeks: int = 8, per_week: int = 4):
        a = rng.gamma(2.0, 1.0, n)
        trend = rng.normal(0, 0.15, n)
        cols, y_hidden = {}, None
        for w in range(weeks):
            level = a * np.exp(trend * w)
            present = rng.random(n) < 1 - np.exp(-level)
            for k in range(per_week):
                v = rng.poisson(level * (k + 1)).astype(np.float64)
                v[~present] = np.nan
                cols[f"f{k}_w{w:02d}"] = v
            cols[f"present_w{w:02d}"] = present.astype(np.float64)
            y_hidden = level
        cols["static_age"] = rng.integers(18, 70, n).astype(np.float64)
        p = 1 / (1 + np.exp(3.0 * (np.log(y_hidden + 1e-3)) + 2.0))
        cols["y_dormant"] = (rng.random(n) < p).astype(np.int8)
        cols["user_id"] = np.arange(n)
        return pl.DataFrame(cols)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        make(20000).write_parquet(td / "pool.parquet")
        make(3000).write_parquet(td / "labeled.parquet")
        work = td / "work"
        common = ["--d-model", "64", "--layers", "2", "--heads", "4",
                  "--batch", "256", "--device", "cpu"]
        parser = build_parser()
        cmd_prepare(parser.parse_args(
            ["prepare", "--fit-on", str(td / "pool.parquet"), "--tables",
             str(td / "pool.parquet"), str(td / "labeled.parquet"),
             "--out-dir", str(work), "--n-bins", "16"]))
        cmd_pretrain(parser.parse_args(
            ["pretrain", "--work-dir", str(work), "--tables", "pool",
             "--epochs", "4", "--lr", "1e-3", "--warmup", "20"] + common))
        log = json.loads((work / "pretrain_log.json").read_text())
        assert log[-1]["rec_loss"] < log[0]["rec_loss"], "重建损失没有下降"
        res = {}
        for init in ([], ["--init", str(work / "pretrain.pt")]):
            ft = cmd_finetune(parser.parse_args(
                ["finetune", "--work-dir", str(work), "--table", "labeled",
                 "--label", "y_dormant", "--epochs", "6", "--lr", "1e-3",
                 "--patience", "3"] + init + common))
            pr = cmd_probe(parser.parse_args(
                ["probe", "--work-dir", str(work), "--table", "labeled",
                 "--label", "y_dormant"] + init + common))
            res[ft["mode"]] = ft["test_metrics"]["auc"]
            res[pr["mode"]] = pr["test_metrics"]["auc"]
        print("\n自检通过：流程跑通，重建损失 "
              f"{log[0]['rec_loss']:.3f} → {log[-1]['rec_loss']:.3f}")
        print("测试 AUC（合成数据，只作参考）：" + json.dumps(
            {k: round(v, 4) for k, v in res.items()}, ensure_ascii=False))


# ---------------------------------------------------------------- 命令行

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="拟合分箱，把宽表转成 token")
    p.add_argument("--fit-on", nargs="+", required=True,
                   help="拟合分箱的表：只放预训练池，不放测试折")
    p.add_argument("--tables", nargs="+", required=True, help="要转成 token 的全部表")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-bins", type=int, default=32)
    p.add_argument("--fit-rows", type=int, default=2_000_000,
                   help="拟合分箱最多抽多少行")

    def model_opts(q):
        q.add_argument("--work-dir", required=True)
        q.add_argument("--d-model", type=int, default=128)
        q.add_argument("--layers", type=int, default=4)
        q.add_argument("--heads", type=int, default=4)
        q.add_argument("--dropout", type=float, default=0.1)
        q.add_argument("--batch", type=int, default=512)
        q.add_argument("--lr", type=float, default=3e-4)
        q.add_argument("--mask-rate", type=float, default=0.3)
        q.add_argument("--week-mask-prob", type=float, default=0.5,
                       help="每行有多大概率再整周遮住一周")
        q.add_argument("--device", default="auto")
        q.add_argument("--bf16", action="store_true")
        q.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("pretrain", help="无监督掩码预训练")
    model_opts(p)
    p.add_argument("--tables", nargs="+", required=True,
                   help="预训练池的表名（prepare 时的文件名去掉后缀）")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--out", default=None)

    for name in ("finetune", "probe"):
        p = sub.add_parser(name)
        model_opts(p)
        p.add_argument("--table", required=True, help="有标签的表名")
        p.add_argument("--label", default="y_dormant", choices=LABELS)
        p.add_argument("--init", default=None, help="预训练 checkpoint；不给就是对照组")
        p.add_argument("--gbdt-preds", default=None,
                       help="baselines_gbdt.py --preds-dir 写出的同一折测试打分")
        p.add_argument("--gbdt-model", default="ensemble")
        if name == "finetune":
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--patience", type=int, default=4)
            p.add_argument("--rec-weight", type=float, default=0.5,
                           help="微调时掩码重建损失的权重；0 就是单路微调")
            p.add_argument("--body-lr-scale", type=float, default=0.3,
                           help="预训练主干的学习率倍数")
            p.add_argument("--max-pos-weight", type=float, default=10.0)

    sub.add_parser("selftest", help="合成数据上跑通全流程")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    {"prepare": cmd_prepare, "pretrain": cmd_pretrain, "finetune": cmd_finetune,
     "probe": cmd_probe, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
