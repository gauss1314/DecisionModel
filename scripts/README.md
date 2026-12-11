# 阶段 0 与阶段 1 的脚本

对应[实施方案](../plan/2026-12-11-end-to-end-vs-gbdt-implementation.md)的阶段 0（环境与体检）和阶段 1（数据与 EDA），外加 P0 的 GBDT 基线。

跑过什么、没跑过什么，说清楚：

- `metrics.py` 有自检（`python scripts/test_metrics.py`），我跑过，通过。
- 其余脚本只过了语法检查。本次会话里没有 polars、lightgbm、torch，也下载不到 Hugging Face 的数据文件，所以没有在真数据上跑过。第一次运行请用最小的切片，并留意下面每一步的"要看什么"。

## 跑的顺序

```bash
pip install -r scripts/requirements.txt

# 0. 算力体检：先量清楚固定 shape 和变长 shape 的 MFU 差距
python scripts/bench_npu.py --d-model 512 --layers 12 --ctx 2048 --batch 8
python scripts/bench_npu.py --d-model 512 --layers 12 --ctx 2048 --batch 8 \
    --variable-length

# 1. 数据探查：把方案里所有"待验证"的数字自己数一遍
python scripts/eda_vk_lsvd.py --root /data/VK-LSVD/subsamples/ur0.1
python scripts/eda_yambda.py --file /data/yambda/flat/50m/multi_event.parquet

# 2. 标签与宽表：16 周平铺 + 沉寂标签，三个滚动折
python scripts/build_vk_lsvd_folds.py \
    --root /data/VK-LSVD/subsamples/ur0.1 \
    --items /data/VK-LSVD/metadata/items_metadata.parquet \
    --out-dir /data/work/folds

# 3. 事件序列：P1 和 P2 的输入
python scripts/build_vk_lsvd_sequences.py \
    --root /data/VK-LSVD/subsamples/ur0.1 --out-dir /data/work/seq

# 4. GBDT 基线：先 --trials 5 跑通，再放大
python scripts/baselines_gbdt.py --folds-dir /data/work/folds --trials 100 \
    --cross-fold
```

## 每一步要看什么

| 脚本 | 要看的数字 | 决策门 |
| --- | --- | --- |
| `bench_npu.py` | 固定 shape 的 `mfu_padded`、变长的 `padding_waste` | 固定 shape MFU ≥ 0.25。达不到先解决环境，别往下走模型 |
| `eda_vk_lsvd.py` | 各折的 `positive_rate_dormant`、`dormancy_curve` | 正例率落在 3%–15%，否则调预测期长度 |
| `eda_yambda.py` | `selection_bias.share_active_in_tail` | 接近 1 就说明末期没有真流失用户，报告里必须写明 |
| `build_vk_lsvd_folds.py` | 列数、`positive_rate_*` | 列数约 740，和你现在的输入同量级 |
| `build_vk_lsvd_sequences.py` | `bucket_dist`、`truncated_share` | 多数用户落在小桶就把 `--max-len` 调小，省下的算力加数据量 |
| `baselines_gbdt.py` | 三折的 `lift@5%`、集成相对最好单模的区间 | 集成明显更好就用集成当基线，否则后面的胜利是虚的 |

## 几个刻意的设计

- **主指标是 `lift@5%`，不是 AUC。** 离网营销只触达头部，整体 AUC 的差异可能完全不反映头部差异。调参目标也用它，保证优化方向和判定标准一致。
- **防泄露不只靠时间切分。** 物品侧的频次统计、top-k 取值、semantic ID 码表都按折只用观察期重算；数据集自带的 `train_interactions_rank` 显式不用，因为它是在全部 25 个训练周上算的。
- **缺失值保留 null。** 某周没活跃的用户在该周列上留 null，另给 `present_wNN` 标志位。填 0 会把"没数据"伪装成"值为 0"，和电信"没开某业务"同理。
- **折内按用户切，折间按时间推进。** 每个折是一个时间快照，折内 train/valid/test 用户互不重叠；`--cross-fold` 另外做一次"最早折训练、最晚折测试"的前瞻检查，掉幅就是重训周期的依据。
- **不建 1962 万行的物品嵌入表。** 先按频次映射到 3×256 的码本（semantic ID 的穷人版），词表只有 768 行，不需要分片。华为 TurboGR 报告分片嵌入表的 all-to-all 会把分布式线性度压到 0.6 以下，这样直接绕开。
