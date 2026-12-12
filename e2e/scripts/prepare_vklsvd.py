"""下载 VK-LSVD（deepvk/VK-LSVD，Apache 2.0）的随机用户子集或全量，构造类离网标签，转成三张表并生成配置。

--subset ur0.01（默认，1% 用户，约 10 万人）| ur0.1（10% 用户，约 100 万人，原始文件约 28 GB）|
full（全量，约 1000 万人，原始文件约 449 GB，多一个 test/week_26，只适合 910B 服务器）。

VK-LSVD 只按周分文件、没有逐条时间戳，所以这里的"日级序列"实际是周级序列：一个时间步 = 一周，
配置里 data.time_unit = week（关闭星期几嵌入）。宽表按 4 周聚合，比序列粗一级。

用法：python scripts/prepare_vklsvd.py [--subset ur0.01] [--raw-dir data/raw/vklsvd] [--out-dir data/vklsvd_ur001]
标签定义和时间切分见 docs/03_公开数据集验证.md。
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from _common import ROOT  # noqa: F401

from churnseq.data.public import daily_table, dense_from_long, group_pattern, hf_download, wide_and_labels
from churnseq.utils import log

REPO = "deepvk/VK-LSVD"


def week_files(subset: str):
    """(仓库内路径, 周序号)。子集只有第 0～25 周；全量多一个 test/week_26。"""
    sub = "interactions" if subset == "full" else f"subsamples/{subset}"
    files = [(f"{sub}/train/week_{i:02d}.parquet", i) for i in range(25)] + [(f"{sub}/validation/week_25.parquet", 25)]
    if subset == "full":
        files.append((f"{sub}/test/week_26.parquet", 26))
    return files


START = dt.date(2026, 1, 5)       # 原始数据没有日期，第 0 周对齐到一个周一
METRICS = ["views", "watch_min", "long_views", "likes", "dislikes", "shares", "bookmarks",
           "author_clicks", "comment_opens"]
SEQ_LEN, WINDOW, LOOKBACK, MIN_TENURE = 12, 4, 4, 4   # 单位：周


def aggregate_week(path: Path, week: int) -> pd.DataFrame:
    """一周的曝光 -> 每个用户一行。用 polars 流式聚合，全量的一周（约 13 GB、十几亿行）也不用整表进内存。"""
    import polars as pl
    i32 = lambda c: pl.col(c).cast(pl.Int32).sum()  # noqa: E731
    ts = pl.col("timespent").cast(pl.Float32)
    agg = (pl.scan_parquet(path).group_by("user_id").agg(
        pl.len().cast(pl.Int32).alias("views"), (ts.sum() / 60).alias("watch_min"),
        (ts >= 10).cast(pl.Int32).sum().alias("long_views"),
        i32("like").alias("likes"), i32("dislike").alias("dislikes"), i32("share").alias("shares"),
        i32("bookmark").alias("bookmarks"), i32("click_on_author").alias("author_clicks"),
        i32("open_comments").alias("comment_opens"),
    ).collect(engine="streaming")).to_pandas()
    agg["week"] = week
    log(f"  第 {week} 周：{int(agg['views'].sum()):,} 条曝光，{len(agg):,} 个用户")
    return agg


def write_config(out_dir: Path, T: int, train, val, test, name: str):
    base = yaml.safe_load(open(ROOT / "configs" / "synthetic_cpu.yaml", encoding="utf-8"))
    d = lambda i: str(START + dt.timedelta(days=int(i)))  # noqa: E731  一个时间步在时间轴上占一天
    base["paths"] = {k: str(out_dir / f"{k}.parquet") for k in ["daily", "wide", "labels"]}
    base["paths"]["output_dir"] = f"outputs/{name}"
    base["data"].update({"start_date": str(START), "num_days": int(T), "time_unit": "week", "metrics": METRICS,
                         "wide_categorical": ["gender", "geo"], "wide_group_patterns": [group_pattern(METRICS)]})
    base["time"].update({"seq_len": SEQ_LEN, "label_gap": 0, "label_window": WINDOW,
                         "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    pt = base["pretrain"]
    pt.update({"cutoff_stride": 1, "min_observed_days": 3})
    pt["mask"].update({"span_min": 1, "span_max": 3})
    pt["forecast"].update({"horizon": WINDOW, "zero_metrics": ["views"], "positive_metrics": ["likes"]})
    path = ROOT / "configs" / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# 由 scripts/prepare_vklsvd.py 生成：{name}，时间步 = 周（时间轴上每步记为一天）。\n"
                "# 类离网标签 = 截止周后 4 周无任何曝光。模型和训练参数沿用 synthetic_cpu.yaml。\n")
        yaml.safe_dump(base, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default="ur0.01", choices=["ur0.01", "ur0.1", "full"])
    p.add_argument("--raw-dir", default="data/raw/vklsvd")
    p.add_argument("--out-dir", default=None, help="默认 data/<名字>，名字是 vklsvd_ur001 / vklsvd_ur01 / vklsvd_full")
    a = p.parse_args()
    name = {"ur0.01": "vklsvd_ur001", "ur0.1": "vklsvd_ur01", "full": "vklsvd_full"}[a.subset]
    raw, out = Path(a.raw_dir), Path(a.out_dir or f"data/{name}")
    out.mkdir(parents=True, exist_ok=True)

    parts = [aggregate_week(hf_download(REPO, f, raw), w) for f, w in week_files(a.subset)]
    agg = pd.concat(parts, ignore_index=True)
    users, X, obs = dense_from_long(agg, "user_id", "week", METRICS)
    T = X.shape[1]
    log(f"用户 {len(users):,}，{T} 周")

    meta = pq.read_table(hf_download(REPO, "metadata/users_metadata.parquet", raw),
                         columns=["user_id", "age", "gender", "geo"]).to_pandas()
    meta = meta[meta["user_id"].isin(users)]
    meta["user_id"] = meta["user_id"].astype(str)
    meta["gender"] = meta["gender"].astype(str)
    meta["geo"] = meta["geo"].astype(str)

    test = T - WINDOW
    val = test - WINDOW
    train = [c for c in range(val - WINDOW - 2, val - WINDOW + 1) if c >= SEQ_LEN]
    log(f"切点（第几周）：训练 {train}，验证 {val}，测试 {test}")
    to_date = lambda i: START + dt.timedelta(days=int(i))  # noqa: E731

    daily = daily_table(users, X, obs, METRICS, START)
    wide, labels = wide_and_labels(users, X, obs, METRICS, train + [val, test], block=4, n_blocks=3,
                                   label_window=WINDOW, active_lookback=LOOKBACK, min_tenure=MIN_TENURE,
                                   to_date=to_date, static=meta)
    for tname, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        df.to_parquet(out / f"{tname}.parquet", index=False)
        log(f"{tname}: {df.shape} -> {out / tname}.parquet")
    write_config(out, T, train, val, test, name)


if __name__ == "__main__":
    main()
