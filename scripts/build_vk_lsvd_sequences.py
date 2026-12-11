"""把 VK-LSVD 的周文件转成按用户的事件序列，给 P1 和 P2 用。

和宽表的区别：宽表把一周压成几十个聚合数，序列保留事件级粒度。上一份
调研的结论是，端到端相对 GBDT 的差距正是在这个粒度上打开的，所以这份
数据是整个项目的主要赌注。

两件要注意的事：
1. 严格只取观察期的周，并按折分别产出。预训练数据也要按折截断，否则
   折 A 的模型会见过折 A 预测期的行为（实施方案 5.3）。
2. VK-LSVD 没有时间戳列，只有周文件和行序。所以时间信息只有"第几周"
   加"周内的相对次序"，比 Yambda 粗。这一点要写进报告，别当成秒级序列。

物品 ID 有 1962 万个，不建嵌入表：先按出现频次映射到 3 个 256 维码本
（semantic ID 的穷人版），等 RQ-VAE 训好再替换。这样词表只有 768 行，
不需要分片，也避开 TurboGR 报告的 all-to-all 瓶颈。

用法：
    python scripts/build_vk_lsvd_sequences.py \
        --root /data/VK-LSVD/subsamples/ur0.1 \
        --out-dir /data/work/seq --fold A --max-len 2048
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl

WEEK_RE = re.compile(r"week_(\d+)")
BUCKETS = (256, 512, 1024, 2048)
CODEBOOK = 256          # 每个码本的大小
N_CODEBOOKS = 3

FOLDS = {
    "A": {"obs": (0, 15)},
    "B": {"obs": (2, 17)},
    "C": {"obs": (6, 21)},
}


def discover_weeks(root: Path) -> dict[int, Path]:
    weeks: dict[int, Path] = {}
    for p in sorted(root.rglob("week_*.parquet")):
        m = WEEK_RE.search(p.name)
        if m and int(m.group(1)) not in weeks:
            weeks[int(m.group(1))] = p
    return weeks


def item_codes(weeks: dict[int, Path], obs: tuple[int, int]) -> pl.DataFrame:
    """按观察期内的出现频次给每个 item 三段码。

    只用观察期统计，所以每折的码表不同——这是有意的，用全期频次会泄露。
    """
    parts = [pl.scan_parquet(weeks[w]).select("item_id")
             for w in range(obs[0], obs[1] + 1) if w in weeks]
    freq = (pl.concat(parts).group_by("item_id").agg(pl.len().alias("n"))
            .sort(["n", "item_id"], descending=[True, False])
            .with_row_index("rank")
            .collect(engine="streaming"))
    r = pl.col("rank")
    return freq.with_columns(
        (r // (CODEBOOK ** 2) % CODEBOOK).cast(pl.Int32).alias("sid0"),
        (r // CODEBOOK % CODEBOOK).cast(pl.Int32).alias("sid1"),
        (r % CODEBOOK).cast(pl.Int32).alias("sid2"),
    ).select(["item_id", "sid0", "sid1", "sid2", "n", "rank"])


def build(weeks: dict[int, Path], obs: tuple[int, int], codes: pl.DataFrame,
          max_len: int) -> pl.DataFrame:
    frames = []
    for w in range(obs[0], obs[1] + 1):
        lf = pl.scan_parquet(weeks[w])
        cols = lf.collect_schema().names()
        keep = ["user_id", "item_id"]
        for c in ("timespent", "like", "dislike", "share", "bookmark",
                  "place", "platform"):
            if c in cols:
                keep.append(c)
        frames.append(lf.select(keep)
                      .with_row_index("pos_in_week")
                      .with_columns(pl.lit(w - obs[0], dtype=pl.Int16)
                                    .alias("week")))
    events = pl.concat(frames).join(codes.lazy().select(
        ["item_id", "sid0", "sid1", "sid2"]), on="item_id", how="left")

    # 时长分桶：原始 timespent 是 0-255，分 16 档当离散 token
    if "timespent" in events.collect_schema().names():
        events = events.with_columns(
            (pl.col("timespent") // 16).cast(pl.Int16).alias("tsbin"))

    agg_cols = [c for c in ("sid0", "sid1", "sid2", "week", "tsbin",
                            "place", "platform", "like", "dislike")
                if c in events.collect_schema().names()]
    seq = (events.sort(["user_id", "week", "pos_in_week"])
           .group_by("user_id", maintain_order=True)
           .agg([pl.col(c).alias(c) for c in agg_cols] + [pl.len().alias("n_ev")])
           .collect(engine="streaming"))

    # 只保留最后 max_len 个事件：离网预测里近期行为信息量最大
    seq = seq.with_columns(
        [pl.col(c).list.tail(max_len).alias(c) for c in agg_cols],
        pl.col("n_ev").clip(upper_bound=max_len).alias("len"),
    )
    bucket = pl.when(pl.col("len") <= BUCKETS[0]).then(BUCKETS[0])
    for b in BUCKETS[1:]:
        bucket = bucket.when(pl.col("len") <= b).then(b)
    return seq.with_columns(bucket.otherwise(BUCKETS[-1]).alias("bucket"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", choices=sorted(FOLDS) + ["all"], default="all")
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    weeks = discover_weeks(args.root)
    if not weeks:
        sys.exit(f"{args.root} 下没找到 week_NN.parquet")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = sorted(FOLDS) if args.fold == "all" else [args.fold]
    summary = {}
    for name in names:
        obs = FOLDS[name]["obs"]
        if any(w not in weeks for w in range(obs[0], obs[1] + 1)):
            print(f"折 {name} 缺周文件，跳过")
            continue
        print(f"\n=== 折 {name} 观察期 {obs} ===")
        codes = item_codes(weeks, obs)
        codes.write_parquet(args.out_dir / f"item_codes_{name}.parquet")
        seq = build(weeks, obs, codes, args.max_len)
        path = args.out_dir / f"seq_{name}.parquet"
        seq.write_parquet(path)

        dist = (seq.group_by("bucket").agg(pl.len().alias("users"))
                .sort("bucket").to_dicts())
        q = [0.5, 0.9, 0.99]
        summary[name] = {
            "users": len(seq),
            "items_in_obs": len(codes),
            "len_mean": round(float(seq["len"].mean()), 1),
            "len_quantiles": {str(x): float(seq["len"].quantile(x)) for x in q},
            "truncated_share": round(float(
                (seq["n_ev"] > args.max_len).cast(pl.Int8).mean()), 4),
            "bucket_dist": dist,
            "path": str(path),
        }
        print(json.dumps(summary[name], indent=2, ensure_ascii=False))

    (args.out_dir / "seq_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n看 bucket_dist：如果绝大多数用户落在最小的桶里，上下文 2048 "
          "就是浪费，先把 --max-len 调小再训，省下来的算力去加数据量。")


if __name__ == "__main__":
    main()
