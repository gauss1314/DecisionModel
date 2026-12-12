"""调好参数的 GBDT 基线，多种子：用来判断端到端模型是不是"稳定超过 GBDT"。

1. 在验证集上用 Optuna（TPE）搜 LightGBM 参数，目标是验证集 PR-AUC（比前 5% 命中率平滑，搜索更稳）；
   每组参数都在验证集上早停。
2. 用最好的参数换 n 个种子重训（行采样、列采样随种子变），每个种子的分数和它们的平均都写下来。

样本、特征与 gbdt_baseline.py 完全一致（同一张宽表、同一批训练/验证/测试样本），只是参数调过。

用法：python scripts/gbdt_tuned.py --config <配置> [--trials 60] [--seeds 0,1,2,3,4]
产物：<output_dir>/gbdt_tuned/{scores.parquet, best_params.json}，<output_dir>/metrics/gbdt_tuned.json
"""

import os
import time

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from _common import config_from, parser

from churnseq.config import output_dir
from churnseq.eval.gbdt import load_gbdt_frame
from churnseq.eval.metrics import churn_metrics, format_metrics
from churnseq.utils import load_json, log, save_json


THREADS = os.cpu_count() or 4


def fit(params, tr, va, cols, seed, rounds=5000, es=200):
    p = {"objective": "binary", "verbose": -1, "seed": seed, "num_threads": THREADS, **params}
    dtr = lgb.Dataset(tr[cols], tr["label"], free_raw_data=False)
    dva = lgb.Dataset(va[cols], va["label"], reference=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(es, verbose=False)])


def space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 1000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.2, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [63, 255]),
    }


def main():
    p = parser(__doc__)
    p.add_argument("--trials", type=int, default=60)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--threads", type=int, default=None, help="LightGBM 线程数，默认等于 CPU 核数")
    p.add_argument("--warm-start", default=None,
                   help="另一次调参的 best_params.json（例如小数据上调出来的），作为第二组先试，搜索从它附近开始更快")
    a = p.parse_args()
    global THREADS
    THREADS = a.threads or THREADS
    cfg = config_from(a)
    base, cols = load_gbdt_frame(cfg)
    tr, va, te = (base[base["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"])
    log(f"训练 {len(tr)} 行，验证 {len(va)} 行，测试 {len(te)} 行，特征 {len(cols)} 个")

    t0 = time.time()

    def objective(trial):
        m = fit(space(trial), tr, va, cols, seed=0)
        pv = m.predict(va[cols], num_iteration=m.best_iteration)
        trial.set_user_attr("best_iteration", m.best_iteration)
        return average_precision_score(va["label"], pv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(cfg.seed)))
    # 第一组试默认参数，保证调参后不会比原基线差
    study.enqueue_trial({"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 50, "feature_fraction": 0.8,
                         "bagging_fraction": 0.8, "lambda_l1": 1e-3, "lambda_l2": 1.0, "min_gain_to_split": 0.0,
                         "max_bin": 255})
    if a.warm_start:
        ws = load_json(a.warm_start)
        study.enqueue_trial({k: v for k, v in ws.items() if k != "bagging_freq"})
    study.optimize(objective, n_trials=a.trials,
                   callbacks=[lambda s, t: log(f"  第 {t.number} 组 验证 PR-AUC={t.value:.4f}（最好 {s.best_value:.4f}）")
                              if t.number % 10 == 0 or t.number == a.trials - 1 else None])
    best = {**study.best_params, "bagging_freq": 1}
    log(f"调参 {a.trials} 组用时 {time.time() - t0:.0f}s，最好验证 PR-AUC={study.best_value:.4f}，参数 {best}")

    seeds = [int(x) for x in a.seeds.split(",")]
    keep = ["split", "user_id", "cutoff", "label"]
    frames = {s: part[keep].copy() for s, part in [("val", va), ("test", te)]}
    per_seed = []
    for sd in seeds:
        m = fit(best, tr, va, cols, seed=sd)
        r = {"seed": sd, "best_iteration": m.best_iteration}
        for s, part in [("val", va), ("test", te)]:
            sc = m.predict(part[cols], num_iteration=m.best_iteration)
            frames[s][f"score_s{sd}"] = sc
            r[s] = churn_metrics(part["label"].to_numpy(), sc, cfg.eval.topk)
        log(f"  种子 {sd}：{m.best_iteration} 棵树，test {format_metrics(r['test'], cfg.eval.topk)}")
        per_seed.append(r)
    sc_cols = [f"score_s{sd}" for sd in seeds]
    res = {"name": "GBDT（宽表，调参 + 多种子）", "trials": a.trials, "best_val_pr_auc": study.best_value,
           "best_params": best, "seeds": seeds, "per_seed": per_seed}
    for s in ["val", "test"]:
        frames[s]["score"] = frames[s][sc_cols].mean(axis=1)
        res[f"ensemble_{s}"] = churn_metrics(frames[s]["label"].to_numpy(), frames[s]["score"].to_numpy(), cfg.eval.topk)
    log(f"[gbdt_tuned] {len(seeds)} 种子平均 test: {format_metrics(res['ensemble_test'], cfg.eval.topk)}")
    d = output_dir(cfg, "gbdt_tuned")
    pd.concat([frames["val"], frames["test"]], ignore_index=True).to_parquet(d / "scores.parquet", index=False)
    save_json(best, d / "best_params.json")
    save_json(res, output_dir(cfg, "metrics") / "gbdt_tuned.json")


if __name__ == "__main__":
    main()
