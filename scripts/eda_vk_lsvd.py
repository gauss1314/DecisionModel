"""阶段 1 的 VK-LSVD 探查：把实施方案里所有"待验证"的数字自己数一遍。

必须自己数的原因：数据卡写约 407.7 亿次交互，Hugging Face 的 Viewer 报
各 split 合计 493.1 亿行，两个口径不一致；而人均事件数、标签正例率、
序列长度分布直接决定模型规模和上下文长度的选择。

用法：
    python scripts/eda_vk_lsvd.py --root /data/VK-LSVD/subsamples/ur0.1 \
        --out reports/eda_vk_lsvd.json

脚本不假设目录结构，按文件名里的 week_NN 发现并排序周文件，所以全量和
子采样切片都能跑。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl

WEEK_RE = re.compile(r"week_(\d+)")

# 观察期 16 周、间隔 1 周、预测期 4 周，三个滚动折（实施方案 2.2）
FOLDS = {
    "A": {"obs": (0, 15), "gap": 16, "pred": (17, 20)},
    "B": {"obs": (2, 17), "gap": 18, "pred": (19, 22)},
    "C": {"obs": (6, 21), "gap": 22, "pred": (23, 26)},
}


def discover_weeks(root: Path) -> dict[int, Path]:
    weeks: dict[int, Path] = {}
    for p in sorted(root.rglob("week_*.parquet")):
        m = WEEK_RE.search(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx in weeks:
            print(f"[warn] week_{idx:02} 出现多次，用 {weeks[idx]}，忽略 {p}",
                  file=sys.stderr)
            continue
        weeks[idx] = p
    return weeks


def week_stats(path: Path) -> dict:
    lf = pl.scan_parquet(path)
    cols = lf.collect_schema().names()
    aggs = [pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users")]
    if "item_id" in cols:
        aggs.append(pl.col("item_id").n_unique().alias("items"))
    for c in ("timespent", "like", "dislike", "share", "bookmark"):
        if c in cols:
            aggs.append(pl.col(c).mean().alias(f"{c}_mean"))
    out = lf.select(aggs).collect(engine="streaming").to_dicts()[0]
    out["rows_per_user"] = round(out["rows"] / max(1, out["users"]), 2)
    return out


def per_user_events(weeks: dict[int, Path], lo: int, hi: int) -> pl.DataFrame:
    """返回 user_id 和 [lo, hi] 区间内的事件数。"""
    parts = [pl.scan_parquet(weeks[w]).select("user_id")
             for w in range(lo, hi + 1) if w in weeks]
    if not parts:
        return pl.DataFrame({"user_id": [], "n": []})
    return (pl.concat(parts)
            .group_by("user_id").agg(pl.len().alias("n"))
            .collect(engine="streaming"))


def fold_label_stats(weeks: dict[int, Path], fold: dict) -> dict:
    """观察期活跃的用户里，预测期一次都没出现的比例，就是沉寂标签正例率。"""
    obs = per_user_events(weeks, *fold["obs"])
    pred = per_user_events(weeks, *fold["pred"])
    if obs.is_empty() or pred.is_empty():
        return {"available": False}
    joined = obs.join(pred.rename({"n": "n_future"}), on="user_id", how="left")
    joined = joined.with_columns(pl.col("n_future").fill_null(0))
    y = (joined["n_future"] == 0).cast(pl.Int8)
    # y_decay：活跃度跌掉 70% 以上，按周均对齐两个窗口的长度
    obs_weeks = fold["obs"][1] - fold["obs"][0] + 1
    pred_weeks = fold["pred"][1] - fold["pred"][0] + 1
    rate_obs = joined["n"] / obs_weeks
    rate_pred = joined["n_future"] / pred_weeks
    decay = ((rate_pred / rate_obs.clip(1e-9)) < 0.3).cast(pl.Int8)
    q = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    return {
        "available": True,
        "n_users_obs": len(joined),
        "positive_rate_dormant": round(float(y.mean()), 5),
        "positive_rate_decay": round(float(decay.mean()), 5),
        "events_per_user_obs_mean": round(float(joined["n"].mean()), 2),
        "events_per_user_obs_quantiles": {
            str(x): float(joined["n"].quantile(x)) for x in q},
    }


def dormancy_curve(weeks: dict[int, Path], horizon: int = 4) -> list[dict]:
    """逐周看：这一周活跃的用户里，接下来 horizon 周沉寂的比例。

    Yambda 的用户筛选让末期不可能有真流失用户；VK-LSVD 的选择规则论文没写，
    所以这条曲线是检查同类偏差的主要手段。曲线在末尾翘起或塌下来都要警惕。
    """
    idxs = sorted(weeks)
    rows = []
    for w in idxs:
        fut = [x for x in range(w + 1, w + 1 + horizon) if x in weeks]
        if len(fut) < horizon:
            break
        cur = per_user_events(weeks, w, w)
        nxt = per_user_events(weeks, fut[0], fut[-1])
        j = cur.join(nxt.rename({"n": "n_future"}), on="user_id", how="left")
        j = j.with_columns(pl.col("n_future").fill_null(0))
        rows.append({
            "week": w,
            "active_users": len(j),
            "dormant_next_%dw" % horizon: round(
                float((j["n_future"] == 0).cast(pl.Int8).mean()), 5),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/eda_vk_lsvd.json"))
    ap.add_argument("--skip-curve", action="store_true",
                    help="沉寂曲线要扫全部周，想先看快结果就跳过")
    args = ap.parse_args()

    weeks = discover_weeks(args.root)
    if not weeks:
        sys.exit(f"{args.root} 下没找到 week_NN.parquet")
    print(f"发现 {len(weeks)} 个周文件：{sorted(weeks)}")

    report: dict = {"root": str(args.root), "weeks_found": sorted(weeks)}

    report["per_week"] = []
    for w in sorted(weeks):
        s = week_stats(weeks[w])
        s["week"] = w
        report["per_week"].append(s)
        print(f"week_{w:02} rows={s['rows']:,} users={s['users']:,} "
              f"rows/user={s['rows_per_user']}")

    report["totals"] = {
        "rows": sum(s["rows"] for s in report["per_week"]),
        "max_users_in_a_week": max(s["users"] for s in report["per_week"]),
    }

    report["folds"] = {}
    for name, fold in FOLDS.items():
        st = fold_label_stats(weeks, fold)
        report["folds"][name] = {**fold, **st}
        if st.get("available"):
            print(f"折 {name}: 用户 {st['n_users_obs']:,} "
                  f"沉寂正例率 {st['positive_rate_dormant']:.3%} "
                  f"衰减正例率 {st['positive_rate_decay']:.3%}")
        else:
            print(f"折 {name}: 周文件不够，跳过")

    if not args.skip_curve:
        report["dormancy_curve"] = dormancy_curve(weeks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n写入 {args.out}")
    print("判定（实施方案阶段 1 的决策门）：正例率落在 3%–15%。"
          "偏高就缩短预测期或放宽标签，偏低就拉长预测期。")


if __name__ == "__main__":
    main()
