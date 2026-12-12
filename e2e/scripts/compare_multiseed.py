"""多种子比较：端到端模型 vs 调好参数的 GBDT，测试集上配对 bootstrap。

读 gbdt_tuned.py 的分数（每个种子一列）和 finetune.py --seeds 的分数（每个种子一个目录 finetune_<名字>_s<种子>）。
输出三样东西：
1. 单种子：每个模型各种子测试指标的均值和标准差，以及"端到端第 i 个种子 vs GBDT 第 i 个种子"的胜负；
2. 种子集成：各自把种子分数平均，再做配对 bootstrap（按用户重采样），给出差值和 95% 区间；
3. 诊断（不算端到端赢）：端到端集成与 GBDT 集成按排名平均后，相对 GBDT 的提升。

用法：python scripts/compare_multiseed.py --config <配置> --nn transformer_wide+seq_scratch[,其他名字] [--n-boot 1000]
结果写到 <output_dir>/metrics/multiseed_vs_gbdt.json，并打印 Markdown 表格。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from _common import config_from, parser

from churnseq.config import output_dir
from churnseq.utils import save_json

KEYS = ["user_id", "cutoff"]
MET = ["p@1%", "p@5%", "p@10%", "auc", "pr_auc"]


def precision_at(y, s, k):
    n = max(1, int(round(len(y) * k)))
    idx = np.argpartition(-s, n - 1)[:n]
    return y[idx].mean()


def metrics(y, s):
    return {"p@1%": precision_at(y, s, 0.01), "p@5%": precision_at(y, s, 0.05), "p@10%": precision_at(y, s, 0.10),
            "auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def load_nn(root: Path, name: str) -> pd.DataFrame:
    files = sorted(root.glob(f"finetune_{name}_s*/scores.parquet"))
    if not files:
        raise SystemExit(f"找不到 {root}/finetune_{name}_s*/scores.parquet，请先跑 finetune.py --seeds")
    out = None
    for f in files:
        sd = f.parent.name.rsplit("_s", 1)[1]
        d = pd.read_parquet(f)
        d = d[d["split"] == "test"][KEYS + ["score"]].rename(columns={"score": f"score_s{sd}"})
        d["user_id"] = d["user_id"].astype(str)
        out = d if out is None else out.merge(d, on=KEYS, how="inner")
    return out


def main():
    p = parser(__doc__)
    p.add_argument("--nn", required=True, help="逗号分隔的端到端实验名（不带 _s<种子>）")
    p.add_argument("--gbdt", default="gbdt_tuned")
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    cfg = config_from(a)
    root = Path(cfg.paths.output_dir)
    g = pd.read_parquet(root / a.gbdt / "scores.parquet")
    g = g[g["split"] == "test"].copy()
    g["user_id"] = g["user_id"].astype(str)
    gcols = sorted([c for c in g.columns if c.startswith("score_s")])
    df = g[KEYS + ["label"] + gcols].rename(columns={c: "gbdt_" + c for c in gcols})
    names = a.nn.split(",")
    ncols = {}
    for n in names:
        d = load_nn(root, n)
        cs = [c for c in d.columns if c.startswith("score_s")]
        ncols[n] = [f"{n}|{c}" for c in cs]
        df = df.merge(d.rename(columns={c: f"{n}|{c}" for c in cs}), on=KEYS, how="inner")
    if len(df) != len(g):
        raise SystemExit(f"测试样本对不上：GBDT {len(g)} 行，合并后 {len(df)} 行")
    y = df["label"].to_numpy()
    gcols = ["gbdt_" + c for c in gcols]
    ens = {"gbdt": df[gcols].mean(1).to_numpy()}
    for n in names:
        ens[n] = df[ncols[n]].mean(1).to_numpy()
        # 诊断：端到端集成与 GBDT 集成排名平均
        ens[n + "+gbdt(rank)"] = (rankdata(ens[n]) + rankdata(ens["gbdt"])) / (2 * len(y))

    out = {"n_test": int(len(y)), "n_pos": int(y.sum()), "positive_rate": float(y.mean()),
           "gbdt_seeds": len(gcols), "single_seed": {}, "seed_pairs": {}, "ensemble": {}, "diff_vs_gbdt": {}}
    print(f"测试样本 {len(y)}，正例 {int(y.sum())}（{y.mean():.4f}），GBDT {len(gcols)} 个种子\n")
    print("单种子（均值 ± 标准差）")
    print("| 模型 | 种子数 | " + " | ".join(MET) + " |\n|---|---|" + "---|" * len(MET))
    for n, cs in [("gbdt", gcols)] + [(n, ncols[n]) for n in names]:
        m = pd.DataFrame([metrics(y, df[c].to_numpy()) for c in cs])
        out["single_seed"][n] = {k: {"mean": float(m[k].mean()), "std": float(m[k].std(ddof=1)) if len(m) > 1 else 0.0}
                                 for k in MET}
        print(f"| {n} | {len(cs)} | " + " | ".join(f"{m[k].mean():.4f} ± {m[k].std(ddof=1) if len(m) > 1 else 0:.4f}"
                                                   for k in MET) + " |")
    for n in names:
        k = min(len(gcols), len(ncols[n]))
        d = [metrics(y, df[ncols[n][i]].to_numpy())["p@5%"] - metrics(y, df[gcols[i]].to_numpy())["p@5%"]
             for i in range(k)]
        out["seed_pairs"][n] = {"p@5%_diffs": [float(x) for x in d], "wins": int(sum(x > 0 for x in d)), "pairs": k}

    users, uidx = np.unique(df["user_id"].to_numpy(), return_inverse=True)
    one_row = len(users) == len(y)
    rows = None if one_row else np.split(np.argsort(uidx, kind="stable"), np.cumsum(np.bincount(uidx))[:-1])
    rng = np.random.default_rng(int(cfg.seed))
    point = {c: metrics(y, s) for c, s in ens.items()}
    out["ensemble"] = point
    others = [c for c in ens if c != "gbdt"]
    boots = {c: [] for c in others}
    for _ in range(a.n_boot):
        if one_row:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([rows[i] for i in rng.integers(0, len(users), len(users))])
        mb = metrics(y[idx], ens["gbdt"][idx])
        for c in others:
            m = metrics(y[idx], ens[c][idx])
            boots[c].append({k: m[k] - mb[k] for k in MET})
    print(f"\n种子集成 vs GBDT 集成（bootstrap {a.n_boot} 次，95% 区间）")
    print("| 模型 | " + " | ".join(f"{k} 差值 [区间]" for k in MET) + " |\n|---|" + "---|" * len(MET))
    print("| gbdt | " + " | ".join(f"{point['gbdt'][k]:.4f}" for k in MET) + " |")
    for c in others:
        b = pd.DataFrame(boots[c])
        res = {}
        for k in MET:
            lo, hi = np.percentile(b[k], [2.5, 97.5])
            res[k] = {"value": float(point[c][k]), "diff": float(point[c][k] - point["gbdt"][k]),
                      "lo": float(lo), "hi": float(hi), "p_le_0": float((b[k] <= 0).mean())}
        out["diff_vs_gbdt"][c] = res
        print(f"| {c} | " + " | ".join(f"{res[k]['diff']:+.4f} [{res[k]['lo']:+.4f}, {res[k]['hi']:+.4f}]" for k in MET)
              + " |")
    for n in names:
        sp = out["seed_pairs"][n]
        print(f"\n{n}：单种子配对 P@5% 胜 {sp['wins']}/{sp['pairs']}，差值 "
              + ", ".join(f"{x:+.4f}" for x in sp["p@5%_diffs"]))
    save_json(out, output_dir(cfg, "metrics") / "multiseed_vs_gbdt.json")


if __name__ == "__main__":
    main()
