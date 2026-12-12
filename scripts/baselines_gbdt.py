"""P0 的公平对比：把 GBDT 基线做到位，再谈端到端能不能打赢。

这一步最容易糊弄，也最决定结论。上一份调研里的结论是：在聚合宽表上，
最好的深度模型只能和调好的 GBDT 打平。所以如果基线没调好就宣布胜利，
这个项目后面所有的数字都不可信。

这里做的是：三个滚动折 × 三个 GBDT × Optuna 调参，统一用 lift@5% 作主
指标，并给出和基线差值的 bootstrap 置信区间。

用法：
    python scripts/baselines_gbdt.py --folds-dir /data/work/folds \
        --label y_dormant --trials 100 --out reports/p0_baselines.json

先用 --trials 5 跑通流程，再放大。单次训练耗时先在一个折上量一遍，
再决定 trials 和并行度：GBDT 跑在 CPU 上，8 张 NPU 对它没有帮助。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from metrics import bootstrap_delta, evaluate

MAIN_METRIC = "lift@5%"


def load_fold(path: Path, label: str):
    df = pl.read_parquet(path)
    drop = {"user_id", "y_dormant", "y_decay", "imp_total"}
    feats = [c for c in df.columns if c not in drop]
    x = df.select(feats).to_numpy().astype(np.float32)
    y = df[label].to_numpy().astype(np.int8)
    ids = df["user_id"].to_numpy() if "user_id" in df.columns else np.arange(len(df))
    return x, y, feats, ids


def split_users(n: int, seed: int = 0, shares=(0.6, 0.2, 0.2)):
    """折内按用户切 train / valid / test，三份互不重叠。

    为什么不在折内按时间再切：折本身已经是一个时间快照（观察期固定、
    预测期固定），折与折之间才是时间推进。所以折内只能按用户切，
    用 valid 早停和调参，用 test 报指标；跨折的前瞻泛化另外算
    （见 --cross-fold）。
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(n * shares[0])
    b = a + int(n * shares[1])
    return idx[:a], idx[a:b], idx[b:]


def fit_lightgbm(params, xtr, ytr, xva, yva):
    import lightgbm as lgb
    ds_tr = lgb.Dataset(xtr, ytr)
    ds_va = lgb.Dataset(xva, yva, reference=ds_tr)
    base = {"objective": "binary", "metric": "auc", "verbosity": -1,
            "feature_pre_filter": False}
    model = lgb.train({**base, **params}, ds_tr, num_boost_round=3000,
                      valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return lambda x: model.predict(x, num_iteration=model.best_iteration)


def fit_xgboost(params, xtr, ytr, xva, yva):
    import xgboost as xgb
    dtr, dva = xgb.DMatrix(xtr, ytr), xgb.DMatrix(xva, yva)
    base = {"objective": "binary:logistic", "eval_metric": "auc",
            "tree_method": "hist"}
    model = xgb.train({**base, **params}, dtr, num_boost_round=3000,
                      evals=[(dva, "va")], early_stopping_rounds=100,
                      verbose_eval=False)
    return lambda x: model.predict(xgb.DMatrix(x),
                                   iteration_range=(0, model.best_iteration + 1))


def fit_catboost(params, xtr, ytr, xva, yva):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(iterations=3000, eval_metric="AUC",
                               verbose=False, allow_writing_files=False,
                               **params)
    model.fit(xtr, ytr, eval_set=(xva, yva), early_stopping_rounds=100)
    return lambda x: model.predict_proba(x)[:, 1]


SPACES = {
    "lightgbm": (fit_lightgbm, lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": t.suggest_int("num_leaves", 16, 512, log=True),
        "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 20, 2000, log=True),
        "feature_fraction": t.suggest_float("feature_fraction", 0.3, 1.0),
        "bagging_fraction": t.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 50.0, log=True),
    }),
    "xgboost": (fit_xgboost, lambda t: {
        "eta": t.suggest_float("eta", 0.01, 0.3, log=True),
        "max_depth": t.suggest_int("max_depth", 3, 12),
        "min_child_weight": t.suggest_float("min_child_weight", 1e-2, 100, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
    }),
    "catboost": (fit_catboost, lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "depth": t.suggest_int("depth", 4, 10),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": t.suggest_float("random_strength", 1e-3, 10.0, log=True),
    }),
}


def tune_one(name, x, y, idx, trials, seed):
    """在 train 上拟合、valid 上调参和早停，返回可用于任意数据的 predict。"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fit, space = SPACES[name]
    tr, va, _ = idx
    xtr, ytr, xva, yva = x[tr], y[tr], x[va], y[va]

    def objective(t):
        predict = fit(space(t), xtr, ytr, xva, yva)
        # 调参也用 lift@5% 作目标，别用 AUC：优化目标要和判定标准一致
        return evaluate(yva, predict(xva))[MAIN_METRIC]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    predict = fit(space(optuna.trial.FixedTrial(study.best_params)),
                  xtr, ytr, xva, yva)
    return predict, study.best_params, study.best_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-dir", type=Path, required=True)
    ap.add_argument("--label", default="y_dormant", choices=["y_dormant", "y_decay"])
    ap.add_argument("--models", nargs="+", default=list(SPACES),
                    choices=list(SPACES))
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cross-fold", action="store_true",
                    help="再做一次最早折训练、最晚折测试的前瞻检查")
    ap.add_argument("--out", type=Path, default=Path("reports/p0_baselines.json"))
    ap.add_argument("--preds-dir", type=Path, default=None,
                    help="把每折测试集打分写成 parquet，给 pretrain_masktab.py "
                         "--gbdt-preds 算 bootstrap 差值")
    args = ap.parse_args()

    folds = sorted(args.folds_dir.glob("fold_*.parquet"))
    if not folds:
        raise SystemExit(f"{args.folds_dir} 下没有 fold_*.parquet，"
                         "先跑 build_vk_lsvd_folds.py")

    report: dict = {"label": args.label, "trials": args.trials, "folds": {}}
    fitted: dict[str, dict] = {}     # 折 -> 模型名 -> predict，供跨折评估
    data: dict[str, tuple] = {}
    for fp in folds:
        fold = fp.stem.replace("fold_", "")
        x, y, feats, ids = load_fold(fp, args.label)
        idx = split_users(len(y), args.seed)
        te = idx[2]
        data[fold] = (x, y, idx)
        print(f"\n=== 折 {fold}: {len(y):,} 行 × {len(feats)} 列, "
              f"正例率 {y.mean():.3%}；train/valid/test="
              f"{len(idx[0]):,}/{len(idx[1]):,}/{len(te):,} ===")
        entry: dict = {"rows": len(y), "features": len(feats),
                       "positive_rate": round(float(y.mean()), 5),
                       "test_rows": len(te), "models": {}}
        preds: dict[str, np.ndarray] = {}
        fitted[fold] = {}
        for name in args.models:
            t0 = time.perf_counter()
            predict, best, best_val = tune_one(name, x, y, idx, args.trials,
                                               args.seed)
            p_te = predict(x[te])
            preds[name] = p_te
            fitted[fold][name] = predict
            entry["models"][name] = {
                "best_params": best,
                "tuning_best_%s" % MAIN_METRIC: round(best_val, 4),
                "test_metrics": {k: round(v, 5)
                                 for k, v in evaluate(y[te], p_te).items()},
                "seconds": round(time.perf_counter() - t0, 1),
            }
            m = entry["models"][name]["test_metrics"]
            print(f"{name:10s} {MAIN_METRIC}={m[MAIN_METRIC]:.3f} "
                  f"auc={m['auc']:.4f} "
                  f"({entry['models'][name]['seconds']}s)")

        if len(preds) > 1:
            # 名次平均集成：如果集成明显好过单模，说明三个 GBDT 各抓到不同
            # 信号，后面要用集成当基线，不是单模，否则胜利是虚的
            ens = np.mean([_rank(v) for v in preds.values()], axis=0)
            entry["ensemble_test_metrics"] = {
                k: round(v, 5) for k, v in evaluate(y[te], ens).items()}
            best_single = max(preds, key=lambda n:
                              entry["models"][n]["test_metrics"][MAIN_METRIC])
            entry["best_single"] = best_single
            entry["ensemble_vs_best_single"] = bootstrap_delta(
                y[te], ens, preds[best_single], MAIN_METRIC, seed=args.seed)
            print(f"集成 {MAIN_METRIC}="
                  f"{entry['ensemble_test_metrics'][MAIN_METRIC]:.3f} "
                  f"（最好单模是 {best_single}）")
        report["folds"][fold] = entry
        if args.preds_dir:
            args.preds_dir.mkdir(parents=True, exist_ok=True)
            cols = {"user_id": ids[te], **preds}
            if len(preds) > 1:
                cols["ensemble"] = ens
            pl.DataFrame(cols).write_parquet(
                args.preds_dir / f"fold_{fold}_{args.label}.parquet")

    # 跨折前瞻检查：在最早的折上训练，到最晚的折上打分。时间越远掉得越多，
    # 掉幅本身就是"模型多久要重训"的依据。
    if args.cross_fold and len(data) > 1:
        src, dst = sorted(data)[0], sorted(data)[-1]
        x_dst, y_dst, idx_dst = data[dst]
        te_dst = idx_dst[2]
        report["cross_fold"] = {"train_on": src, "test_on": dst, "models": {}}
        for name, predict in fitted[src].items():
            p_cross = predict(x_dst[te_dst])
            report["cross_fold"]["models"][name] = {
                k: round(v, 5) for k, v in evaluate(y_dst[te_dst], p_cross).items()}
        print(f"\n跨折（{src} 训练 → {dst} 测试）："
              + json.dumps(report["cross_fold"]["models"], ensure_ascii=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n写入 {args.out}")
    print("把这里最好的那个（通常是集成）当成后面要打败的基线。"
          "判定标准见实施方案 9.3：lift@5% 相对提高 ≥5%，三折都成立，"
          "95% 区间不跨 0。")


def _rank(p: np.ndarray) -> np.ndarray:
    """按名次平均，避免不同模型的分数尺度不一致。"""
    order = np.argsort(np.argsort(p))
    return order / max(1, len(p) - 1)


if __name__ == "__main__":
    main()
