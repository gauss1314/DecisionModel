"""metrics.py 的自检。只依赖 numpy 和 scikit-learn，几秒跑完。

    python scripts/test_metrics.py

指标算错比模型差更危险：你会据此宣布胜利或放弃一条路。所以先验证指标。
"""
from __future__ import annotations

import numpy as np

from metrics import bootstrap_delta, ece, evaluate, lift_at_k, recall_at_k


def main() -> None:
    rng = np.random.default_rng(0)
    n, base = 20000, 0.08
    y = (rng.random(n) < base).astype(np.int8)
    good = np.clip(base + 0.5 * y + rng.normal(0, 0.25, n), 0, 1)
    weak = np.clip(base + 0.2 * y + rng.normal(0, 0.30, n), 0, 1)
    rand = rng.random(n)
    perfect = y + rng.random(n) * 1e-6

    # 完美排序时，前 k 全是正例，lift 就是 1/正例率
    assert abs(lift_at_k(y, perfect, 0.05) - 1 / y.mean()) < 1e-6
    # 随机排序的 lift 应该在 1 附近
    assert 0.8 < lift_at_k(y, rand, 0.05) < 1.2
    # 正例率 8% 时，前 5% 最多装下 5/8 的正例
    assert abs(recall_at_k(y, perfect, 0.05) - 0.05 / base) < 0.01
    # 常数预测恰好等于总体正例率时，等宽分箱的 ECE 为 0
    assert ece(y, np.full(n, y.mean())) < 1e-9

    m_good, m_weak = evaluate(y, good), evaluate(y, weak)
    assert m_good["auc"] > m_weak["auc"] > 0.5
    assert m_good["lift@1%"] > m_good["lift@5%"] > m_good["lift@10%"]

    # 强模型相对弱模型的差值显著，自己和自己不显著，方向要对
    assert bootstrap_delta(y, good, weak, "lift@5%", 300, 1)["significant"]
    assert not bootstrap_delta(y, weak, weak, "lift@5%", 300, 1)["significant"]
    d = bootstrap_delta(y, rand, good, "auc", 300, 1)
    assert d["delta"] < 0 and d["ci_high"] < 0

    print("metrics 自检通过")
    print("good:", {k: round(v, 4) for k, v in m_good.items()})
    print("weak:", {k: round(v, 4) for k, v in m_weak.items()})


if __name__ == "__main__":
    main()
