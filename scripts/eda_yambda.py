"""阶段 1 的 Yambda 探查，重点是量化它的筛选偏差。

Yambda 的论文 3.3 节写明：用户要在前 10 个月有 ≥10 次目标行为，并且在
之后的时段还有 ≥1 次行为，才会进数据集。所以数据末期不存在真正流失的
用户。这不是小瑕疵，它会压低沉寂标签的正例率，并贯穿后面每一张对比表。
这个脚本把偏差量出来，好让报告里能写明白。

时间戳是相对值，按 5 秒分箱；基准代码 constants.py 里 LAST_TIMESTAMP
= 26000000 秒，约 301 天。

用法：
    python scripts/eda_yambda.py --file /data/yambda/flat/50m/multi_event.parquet \
        --out reports/eda_yambda.json

先用 50m 或 500m 的切片跑通，再上 5b。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

DAY = 86400
WEEK = 7 * DAY

# 列名在不同切片里可能不同，按候选顺序解析，解析不到就报错而不是猜
CANDIDATES = {
    "user": ("uid", "user_id"),
    "item": ("item_id", "track_id", "iid"),
    "time": ("timestamp", "ts", "event_time"),
    "event": ("event_type", "event", "type"),
}


def resolve(cols: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for key, names in CANDIDATES.items():
        out[key] = next((n for n in names if n in cols), None)
    for key in ("user", "time"):
        if out[key] is None:
            sys.exit(f"找不到 {key} 列，实际列名是 {cols}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/eda_yambda.json"))
    ap.add_argument("--tail-days", type=int, default=30,
                    help="末期窗口，用来量筛选偏差")
    ap.add_argument("--horizon-weeks", type=int, default=4)
    args = ap.parse_args()

    lf = pl.scan_parquet(args.file)
    cols = lf.collect_schema().names()
    c = resolve(cols)
    print(f"列解析：{c}")

    span = lf.select(
        pl.col(c["time"]).min().alias("t_min"),
        pl.col(c["time"]).max().alias("t_max"),
        pl.len().alias("rows"),
        pl.col(c["user"]).n_unique().alias("users"),
    ).collect(engine="streaming").to_dicts()[0]

    # 时间戳按 5 秒分箱，所以先确认单位：跨度看起来是秒还是分箱序号
    raw_span = span["t_max"] - span["t_min"]
    report: dict = {
        "file": str(args.file),
        "columns": c,
        "rows": span["rows"],
        "users": span["users"],
        "rows_per_user": round(span["rows"] / max(1, span["users"]), 2),
        "t_min": span["t_min"],
        "t_max": span["t_max"],
        "span_if_seconds_days": round(raw_span / DAY, 2),
        "span_if_5s_bins_days": round(raw_span * 5 / DAY, 2),
    }
    print(json.dumps({k: report[k] for k in
                      ("rows", "users", "rows_per_user",
                       "span_if_seconds_days", "span_if_5s_bins_days")},
                     indent=2, ensure_ascii=False))
    print("先看这两个跨度哪个接近 301 天，确定时间戳单位，再往下读结果。")

    unit = DAY if abs(raw_span / DAY - 301) < abs(raw_span * 5 / DAY - 301) else DAY / 5
    report["assumed_unit"] = "seconds" if unit == DAY else "5s_bins"

    if c["event"]:
        report["event_mix"] = (
            lf.group_by(c["event"]).agg(pl.len().alias("rows"))
            .sort("rows", descending=True)
            .collect(engine="streaming").to_dicts())
    if "is_organic" in cols:
        report["organic_share"] = round(float(
            lf.select(pl.col("is_organic").mean())
            .collect(engine="streaming").item()), 4)

    # 每用户事件数与活跃跨度
    per_user = (lf.group_by(c["user"]).agg(
        pl.len().alias("n"),
        pl.col(c["time"]).min().alias("first"),
        pl.col(c["time"]).max().alias("last"),
    ).collect(engine="streaming"))
    q = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    report["events_per_user"] = {
        "mean": round(float(per_user["n"].mean()), 2),
        "quantiles": {str(x): float(per_user["n"].quantile(x)) for x in q},
    }

    # 筛选偏差：末期窗口里仍有行为的用户占比。按论文的筛选规则，这个数
    # 应该接近 100%，那就说明数据里没有真流失用户。
    tail_start = span["t_max"] - args.tail_days * unit
    active_tail = float((per_user["last"] >= tail_start).cast(pl.Int8).mean())
    report["selection_bias"] = {
        "tail_days": args.tail_days,
        "share_active_in_tail": round(active_tail, 4),
        "note": "按论文 3.3 的筛选规则，这个比例接近 1 就说明末期没有真流失"
                "用户，沉寂标签只能当'活跃度骤降'的代理，不是真离网。",
    }
    print(f"末期 {args.tail_days} 天仍活跃的用户占比：{active_tail:.2%}")

    # 周级沉寂曲线：和 VK-LSVD 用同一套口径，便于两个数据集对照
    weekly = (lf.select(
        pl.col(c["user"]).alias("user_id"),
        ((pl.col(c["time"]) - span["t_min"]) / (WEEK / (DAY / unit)))
        .floor().cast(pl.Int32).alias("week"))
        .group_by(["user_id", "week"]).agg(pl.len().alias("n"))
        .collect(engine="streaming"))
    weeks = sorted(weekly["week"].unique().to_list())
    curve = []
    for w in weeks:
        fut = [x for x in range(w + 1, w + 1 + args.horizon_weeks) if x in weeks]
        if len(fut) < args.horizon_weeks:
            break
        cur = weekly.filter(pl.col("week") == w).select("user_id").unique()
        nxt = weekly.filter(pl.col("week").is_between(fut[0], fut[-1]))
        nxt = nxt.select("user_id").unique().with_columns(pl.lit(1).alias("seen"))
        j = cur.join(nxt, on="user_id", how="left")
        curve.append({
            "week": int(w),
            "active_users": len(j),
            "dormant_next": round(float(
                j["seen"].is_null().cast(pl.Int8).mean()), 5),
        })
    report["dormancy_curve"] = curve

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
