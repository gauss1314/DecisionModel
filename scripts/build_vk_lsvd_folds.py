"""把 VK-LSVD 做成"离网类"任务：16 周平铺宽表 + 沉寂标签，三个滚动折。

这份宽表是故意做成你现在那种形状的：每周约 45 个聚合字段 × 16 周 ≈ 740 列。
P0 的公平对比就在这张表上进行，深度模型和 GBDT 吃完全一样的输入。

防泄露的三件事，都在这里落实：
1. 观察期和预测期之间留 1 个 gap 周，避免标签边界上的信息渗入；
2. 物品侧统计按折重算，绝不用数据集自带的 train_interactions_rank，
   因为那是在全部 25 个训练周上算的，对折 A 来说是未来信息；
3. 某周没活跃的用户在该周列上保留 null 并给缺失标志位，不填 0
   ——和电信"没开某业务"同理，填 0 会把"没数据"伪装成"值为 0"。

用法：
    python scripts/build_vk_lsvd_folds.py \
        --root /data/VK-LSVD/subsamples/ur0.1 \
        --items /data/VK-LSVD/metadata/items_metadata.parquet \
        --out-dir /data/work/folds --fold A
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl

WEEK_RE = re.compile(r"week_(\d+)")

FOLDS = {
    "A": {"obs": (0, 15), "gap": 16, "pred": (17, 20)},
    "B": {"obs": (2, 17), "gap": 18, "pred": (19, 22)},
    "C": {"obs": (6, 21), "gap": 22, "pred": (23, 26)},
}

FLAGS = ("like", "dislike", "share", "bookmark", "click_on_author", "open_comments")


def discover_weeks(root: Path) -> dict[int, Path]:
    weeks: dict[int, Path] = {}
    for p in sorted(root.rglob("week_*.parquet")):
        m = WEEK_RE.search(p.name)
        if m and int(m.group(1)) not in weeks:
            weeks[int(m.group(1))] = p
    return weeks


def top_values(weeks: dict[int, Path], obs: tuple[int, int], col: str, k: int
               ) -> list[int]:
    """只用观察期的数据定 top-k 取值，避免未来信息进入特征定义。"""
    parts = [pl.scan_parquet(weeks[w]).select(col)
             for w in range(obs[0], obs[1] + 1) if w in weeks]
    if not parts:
        return []
    vc = (pl.concat(parts).group_by(col).agg(pl.len().alias("n"))
          .sort("n", descending=True).head(k).collect(engine="streaming"))
    return vc[col].to_list()


def week_features(path: Path, week_idx: int, items: pl.LazyFrame,
                  top_places: list[int], top_platforms: list[int]) -> pl.LazyFrame:
    lf = pl.scan_parquet(path)
    cols = lf.collect_schema().names()
    if "item_id" in cols and items is not None:
        lf = lf.join(items, on="item_id", how="left")

    aggs = [pl.len().alias("imp"), pl.col("item_id").n_unique().alias("n_items")]
    if "timespent" in cols:
        aggs += [
            pl.col("timespent").sum().alias("ts_sum"),
            pl.col("timespent").mean().alias("ts_mean"),
            pl.col("timespent").median().alias("ts_med"),
            pl.col("timespent").std().alias("ts_std"),
        ]
    item_cols = items.collect_schema().names() if items is not None else []
    if "duration" in item_cols and "timespent" in cols:
        # 看完率代理：观看秒数 / 视频时长
        aggs.append((pl.col("timespent") / pl.col("duration").clip(1))
                    .mean().alias("compl_mean"))
    if "author_id" in item_cols:
        aggs.append(pl.col("author_id").n_unique().alias("n_authors"))
    for f in FLAGS:
        if f in cols:
            aggs.append(pl.col(f).sum().alias(f"n_{f}"))
    for p in top_places:
        aggs.append((pl.col("place") == p).mean().alias(f"place_{p}"))
    for p in top_platforms:
        aggs.append((pl.col("platform") == p).mean().alias(f"plat_{p}"))

    out = lf.group_by("user_id").agg(aggs)
    rates = [(pl.col(f"n_{f}") / pl.col("imp")).alias(f"{f}_rate")
             for f in FLAGS if f"n_{f}" in out.collect_schema().names()]
    if rates:
        out = out.with_columns(rates)
    out = out.with_columns(pl.lit(1, dtype=pl.Int8).alias("present"))
    return (out.select(pl.all().name.suffix(f"_w{week_idx}"))
            .rename({f"user_id_w{week_idx}": "user_id"}))


def build_fold(weeks: dict[int, Path], fold: dict, items: pl.LazyFrame
               ) -> pl.DataFrame:
    obs, pred = fold["obs"], fold["pred"]
    missing = [w for w in range(obs[0], pred[1] + 1) if w not in weeks]
    if missing:
        sys.exit(f"缺少周文件 {missing}，这个折建不出来")

    top_places = top_values(weeks, obs, "place", 8)
    top_platforms = top_values(weeks, obs, "platform", 5)
    print(f"观察期 top places={top_places} platforms={top_platforms}")

    wide = None
    for k, w in enumerate(range(obs[0], obs[1] + 1)):
        f = week_features(weeks[w], k, items, top_places, top_platforms)
        wide = f if wide is None else wide.join(f, on="user_id", how="full",
                                                coalesce=True)

    # present_wNN 本身就是缺失标志位：该周没活跃就是 null，统一补 0
    present = [c for c in wide.collect_schema().names() if c.startswith("present_w")]
    wide = wide.with_columns([pl.col(c).fill_null(0).cast(pl.Int8) for c in present])

    pred_parts = [pl.scan_parquet(weeks[w]).select("user_id")
                  for w in range(pred[0], pred[1] + 1)]
    future = (pl.concat(pred_parts).group_by("user_id")
              .agg(pl.len().alias("n_future")))

    obs_weeks = obs[1] - obs[0] + 1
    pred_weeks = pred[1] - pred[0] + 1
    imp_cols = [c for c in wide.collect_schema().names() if c.startswith("imp_w")]

    out = (wide.join(future, on="user_id", how="left")
           .with_columns(pl.col("n_future").fill_null(0))
           .with_columns(
               pl.sum_horizontal([pl.col(c).fill_null(0) for c in imp_cols])
               .alias("imp_total"))
           .with_columns(
               (pl.col("n_future") == 0).cast(pl.Int8).alias("y_dormant"),
               ((pl.col("n_future") / pred_weeks)
                / (pl.col("imp_total") / obs_weeks).clip(1e-9) < 0.3)
               .cast(pl.Int8).alias("y_decay"))
           # 观察期完全没有行为的用户不进样本：他们已经沉寂，不是预测对象
           .filter(pl.col("imp_total") > 0)
           .drop("n_future"))
    return out.collect(engine="streaming")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=None,
                    help="items_metadata.parquet，给 author_id 和 duration")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", choices=sorted(FOLDS) + ["all"], default="all")
    args = ap.parse_args()

    weeks = discover_weeks(args.root)
    if not weeks:
        sys.exit(f"{args.root} 下没找到 week_NN.parquet")

    items = None
    if args.items:
        keep = ["item_id", "author_id", "duration"]
        have = pl.scan_parquet(args.items).collect_schema().names()
        items = pl.scan_parquet(args.items).select([c for c in keep if c in have])
        # 数据集自带的 train_interactions_rank 是在全部训练周上算的，对
        # 早期折是未来信息，这里显式不取它
        if "train_interactions_rank" in have:
            print("[note] 跳过 train_interactions_rank：全训练周统计，会泄露")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(FOLDS) if args.fold == "all" else [args.fold]
    summary = {}
    for name in names:
        print(f"\n=== 折 {name} {FOLDS[name]} ===")
        df = build_fold(weeks, FOLDS[name], items)
        path = args.out_dir / f"fold_{name}.parquet"
        df.write_parquet(path)
        summary[name] = {
            "rows": len(df),
            "cols": df.width,
            "positive_rate_dormant": round(float(df["y_dormant"].mean()), 5),
            "positive_rate_decay": round(float(df["y_decay"].mean()), 5),
            "path": str(path),
        }
        print(json.dumps(summary[name], indent=2, ensure_ascii=False))

    (args.out_dir / "folds_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n下一步：python scripts/baselines_gbdt.py --folds-dir "
          f"{args.out_dir}")


if __name__ == "__main__":
    main()
