"""评估指标：排序、头部、校准，以及按用户 bootstrap 的差值置信区间。

主指标是 lift@5%，不是 AUC：离网营销只触达头部，整体 AUC 的差异可能
完全不反映头部差异。见实施方案第 9 节。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def lift_at_k(y: np.ndarray, p: np.ndarray, k: float) -> float:
    """前 k 比例（k=0.05 表示前 5%）里的正例率 / 总体正例率。"""
    n = max(1, int(round(len(y) * k)))
    idx = np.argsort(-p, kind="stable")[:n]
    base = y.mean()
    if base <= 0:
        return float("nan")
    return float(y[idx].mean() / base)


def recall_at_k(y: np.ndarray, p: np.ndarray, k: float) -> float:
    """前 k 比例里抓到的正例占全部正例的比例。"""
    n = max(1, int(round(len(y) * k)))
    idx = np.argsort(-p, kind="stable")[:n]
    total = y.sum()
    if total <= 0:
        return float("nan")
    return float(y[idx].sum() / total)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 20) -> float:
    """等宽分箱的期望校准误差。P3 的期望利润计算依赖它。"""
    edges = np.linspace(0.0, 1.0, bins + 1)
    out, n = 0.0, len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if not m.any():
            continue
        out += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(out)


METRICS = {
    "auc": lambda y, p: float(roc_auc_score(y, p)),
    "pr_auc": lambda y, p: float(average_precision_score(y, p)),
    "lift@1%": lambda y, p: lift_at_k(y, p, 0.01),
    "lift@5%": lambda y, p: lift_at_k(y, p, 0.05),
    "lift@10%": lambda y, p: lift_at_k(y, p, 0.10),
    "recall@5%": lambda y, p: recall_at_k(y, p, 0.05),
    "brier": brier,
    "ece": ece,
}


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {name: fn(np.asarray(y), np.asarray(p)) for name, fn in METRICS.items()}


def bootstrap_delta(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric: str = "lift@5%",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """按用户重抽样，给出 metric(a) - metric(b) 的 95% 置信区间。

    判定"打败 GBDT"要求区间不跨 0（实施方案 9.2、9.3）。a 是候选模型，
    b 是基线。
    """
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    fn = METRICS[metric]
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.sum() == 0 or ys.sum() == len(ys):
            deltas[i] = np.nan
            continue
        deltas[i] = fn(ys, p_a[idx]) - fn(ys, p_b[idx])
    deltas = deltas[~np.isnan(deltas)]
    point = fn(y, p_a) - fn(y, p_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    rel = point / fn(y, p_b) if fn(y, p_b) else float("nan")
    return {
        "metric": metric,
        "delta": float(point),
        "delta_rel": float(rel),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
        "n_boot": len(deltas),
    }
