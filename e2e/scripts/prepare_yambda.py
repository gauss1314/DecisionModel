"""下载 Yambda-50M（yandex/yambda，Apache 2.0），构造类离网标签，转成三张表并生成配置。

用法：python scripts/prepare_yambda.py [--raw-dir data/raw] [--out-dir data/yambda50m]
产物：<out-dir>/{daily,wide,labels}.parquet 和 configs/yambda50m.yaml。
标签定义和时间切分见 docs/03_公开数据集验证.md。
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from _common import ROOT  # noqa: F401  （把 src 加入路径）

from churnseq.data.public import daily_table, dense_from_long, group_pattern, hf_download, wide_and_labels
from churnseq.utils import log

REPO = "yandex/yambda"
FILE = "flat/{size}/multi_event.parquet"
START = dt.date(2026, 1, 1)      # 原始时间戳是匿名化的相对时间，这里只是把第 0 天对齐到一个日期
METRICS = ["listen_cnt", "listen_min", "full_listen_cnt", "skip_cnt", "organic_listen_cnt",
           "distinct_tracks", "like_cnt", "dislike_cnt", "unlike_cnt", "undislike_cnt"]
SEQ_LEN, WINDOW, LOOKBACK, MIN_TENURE = 112, 30, 28, 30


def aggregate(path: Path) -> pd.DataFrame:
    """事件 -> 用户 × 天的指标。用 polars 流式聚合，500M 版本（约 5 亿条事件）也只占几 GB 内存。

    timestamp 的取值已经是秒（只是按 5 秒取整，取值都是 5 的倍数），不要再乘 5。
    数据集说明页写的是"binned into 5s units"，容易误读成"单位是 5 秒"；
    50M 版本的最大值约 2600 万，按秒算约 301 天，乘 5 会变成约 1505 天（4 年多），不合理。
    """
    import polars as pl
    t = pl.scan_parquet(path).select(["uid", "item_id", "timestamp", "is_organic", "event_type",
                                      "played_ratio_pct", "track_length_seconds"])
    et = pl.col("event_type").cast(pl.Utf8)
    lis = et == "listen"
    ratio = pl.col("played_ratio_pct").cast(pl.Float32).fill_null(0)
    length = pl.col("track_length_seconds").cast(pl.Float32).fill_null(0)
    t = t.with_columns((pl.col("timestamp").cast(pl.Int64) // 86400).cast(pl.Int32).alias("day"))
    agg = (t.group_by(["uid", "day"]).agg(
        lis.cast(pl.Int32).sum().alias("listen_cnt"),
        pl.when(lis).then(ratio.clip(upper_bound=100) / 100 * length / 60).otherwise(0).sum()
          .cast(pl.Float32).alias("listen_min"),
        (lis & (ratio >= 50)).cast(pl.Int32).sum().alias("full_listen_cnt"),
        (lis & (ratio < 10)).cast(pl.Int32).sum().alias("skip_cnt"),
        (lis & (pl.col("is_organic") == 1)).cast(pl.Int32).sum().alias("organic_listen_cnt"),
        (et == "like").cast(pl.Int32).sum().alias("like_cnt"),
        (et == "dislike").cast(pl.Int32).sum().alias("dislike_cnt"),
        (et == "unlike").cast(pl.Int32).sum().alias("unlike_cnt"),
        (et == "undislike").cast(pl.Int32).sum().alias("undislike_cnt"),
        pl.col("item_id").filter(lis).n_unique().alias("distinct_tracks"),
    ).collect(engine="streaming"))
    log(f"聚合成 {agg.height:,} 个用户-天，用户 {agg['uid'].n_unique():,}")
    return agg.to_pandas()


def split_cutoffs(T: int, n_train: int, stride: int = WINDOW):
    """测试切点 = T - 30，验证切点再往前 30 天；训练切点从"验证切点 - 30"往前每 stride 天一个，最多 n_train 个。
    stride = 30 时相邻训练切点的标签窗口不重叠；stride 更小时训练样本更多（同一用户在不同切点重复出现，
    标签窗口互相重叠，但都在验证切点之前结束，不碰验证和测试）。"""
    test = T - WINDOW
    val = test - WINDOW
    hist = max(SEQ_LEN, 7 * 16)   # 序列和宽表（16 周）都要有完整历史
    last = val - WINDOW
    train = [last - k * stride for k in range(n_train - 1, -1, -1) if last - k * stride >= hist]
    return train, val, test


def write_config(out_dir: Path, T: int, train, val, test, name: str):
    base = yaml.safe_load(open(ROOT / "configs" / "synthetic_cpu.yaml", encoding="utf-8"))
    d = lambda i: str(START + dt.timedelta(days=int(i)))  # noqa: E731
    base["paths"] = {k: str(out_dir / f"{k}.parquet") for k in ["daily", "wide", "labels"]}
    base["paths"]["output_dir"] = f"outputs/{name}"
    base["data"].update({"start_date": str(START), "num_days": int(T), "time_unit": "day", "metrics": METRICS,
                         "wide_categorical": [], "wide_group_patterns": [group_pattern(METRICS)]})
    base["time"].update({"seq_len": SEQ_LEN, "label_gap": 0, "label_window": WINDOW,
                         "train_cutoffs": [d(c) for c in train], "val_cutoff": d(val), "test_cutoff": d(test)})
    base["pretrain"]["forecast"].update({"zero_metrics": ["listen_cnt"], "positive_metrics": ["like_cnt"]})
    path = ROOT / "configs" / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# 由 scripts/prepare_yambda.py 生成：{name}，类离网标签 = 截止日后 30 天无任何行为。\n"
                "# 模型和训练参数沿用 synthetic_cpu.yaml（CPU 小模型）。\n")
        yaml.safe_dump(base, f, allow_unicode=True, sort_keys=False)
    log(f"配置 -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default="data/raw/yambda")
    p.add_argument("--size", default="50m", choices=["50m", "500m", "5b"],
                   help="50m：1 万用户；500m：10 万用户；5b：100 万用户（5b 只适合 910B 机器，见 e2e/README）")
    p.add_argument("--cutoff-stride", type=int, default=WINDOW,
                   help="训练切点间隔（天）。默认 30 与原验证一致；7 会多出约 4 倍训练样本")
    p.add_argument("--name", default=None, help="数据目录、配置和输出目录名，默认 yambda<size>[_s<stride>]")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--raw-file", default=None, help="已下载的 multi_event.parquet，给出则不下载")
    p.add_argument("--n-train-cutoffs", type=int, default=20,
                   help="训练切点个数上限（每 30 天一个，历史不足 112 天的自动去掉）。50M 版本约 301 天，截断标签窗口后实际得到 3 个")
    p.add_argument("--no-trim-end", action="store_true",
                   help="不按用户最后一次行为的最早一天截断标签窗口（会让最后一个切点的类离网率变成 0）")
    a = p.parse_args()
    name = a.name or f"yambda{a.size}" + ("" if a.cutoff_stride == WINDOW else f"_s{a.cutoff_stride}")
    raw = Path(a.raw_file) if a.raw_file else hf_download(REPO, FILE.format(size=a.size), Path(a.raw_dir))
    out = Path(a.out_dir or f"data/{name}")
    out.mkdir(parents=True, exist_ok=True)

    agg = aggregate(raw)
    users, X, obs = dense_from_long(agg, "uid", "day", METRICS)
    T = X.shape[1]
    log(f"用户 {len(users):,}，时间跨度 {T} 天，有行为的用户-天 {int(obs.sum()):,}")
    # Yambda 的用户是按"数据末尾仍活跃"选出来的：每个用户的最后一次行为都不早于第 286 天（共 301 天）。
    # 标签窗口如果盖到这段时间，所有人都"会回来"，类离网率为 0。所以标签窗口只能用到
    # "所有用户最后一次行为的最早一天"之前，切点从这一天往前推，而不是从数据末尾往前推。
    last = np.where(obs.any(1), T - 1 - np.argmax(obs[:, ::-1], 1), -1)
    label_end = T if a.no_trim_end else int(last.min())
    if label_end < T:
        log(f"所有用户最后一次行为都不早于第 {label_end} 天（数据共 {T} 天）："
            f"标签窗口截止到第 {label_end} 天，之后的 {T - label_end} 天不进任何标签窗口")
    train, val, test = split_cutoffs(label_end, a.n_train_cutoffs, a.cutoff_stride)
    log(f"切点（第几天）：训练 {train}，验证 {val}，测试 {test}")
    to_date = lambda i: START + dt.timedelta(days=int(i))  # noqa: E731

    daily = daily_table(users, X, obs, METRICS, START)
    wide, labels = wide_and_labels(users, X, obs, METRICS, train + [val, test], block=7, n_blocks=16,
                                   label_window=WINDOW, active_lookback=LOOKBACK, min_tenure=MIN_TENURE,
                                   to_date=to_date)
    for tname, df in [("daily", daily), ("wide", wide), ("labels", labels)]:
        df.to_parquet(out / f"{tname}.parquet", index=False)
        log(f"{tname}: {df.shape} -> {out / tname}.parquet")
    write_config(out, T, train, val, test, name)


if __name__ == "__main__":
    main()
