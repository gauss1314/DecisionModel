# e2e：端到端模型（宽表 + 行为序列）对 GBDT 的公开数据验证

这里是端到端 Transformer（宽表字段 token + 日级/周级行为 token，一个模型一起读）在两个公开数据集上
和**调好参数、多种子**的 LightGBM 的对比代码，从 gauss1314/modeldraft 迁过来并做了放大。
设计细节见 `docs/01_设计文档.md`，公开数据集的标签构造见 `docs/03_公开数据集验证.md`，
本轮结果见 `docs/04_放大规模与多种子结果.md`。

## 数据集与规模

| 数据集 | 用户 | 训练样本 | 测试样本（正例） | 在哪跑 |
|---|---|---|---|---|
| Yambda-50M（`--size 50m`） | 1 万 | 2 万（切点每 30 天）/ 8.4 万（每 7 天） | 8,003（293） | 云端 CPU，只做调试 |
| Yambda-500M（`--size 500m`） | 10 万 | 20 万（每 30 天）/ 85 万（每 7 天） | 80,414（2,758） | 云端 CPU |
| Yambda-5B（`--size 5b --cutoff-stride 7`） | 100 万 | 约 900 万 | 约 80 万 | **910B** |
| VK-LSVD 1%（`--subset ur0.01`） | 10 万 | 28 万 | 94,018（3,240） | 云端 CPU |
| VK-LSVD 10%（`--subset ur0.1`） | 100 万 | 281 万 | 939,810（约 3.3 万） | 云端 CPU（很慢，只跑 3 个种子） |
| VK-LSVD 全量（`--subset full`） | 约 1000 万 | 约 2800 万 | 约 940 万 | **910B** |

类离网标签：截止日之后一个标签窗口（Yambda 30 天，VK 4 周）内没有任何行为记 1。
测试集是时间上最后一个切点（out-of-time），验证集是它前一个切点，训练切点都在验证切点之前结束。

## 流程（任何规模都一样）

```bash
cd e2e
pip install -r requirements.txt          # 910B 上另外装与 CANN 版本匹配的 torch_npu

# 1. 准备数据（自动从 Hugging Face 下载）
python scripts/prepare_yambda.py --size 500m                 # 生成 configs/yambda500m.yaml
python scripts/prepare_vklsvd.py --subset ur0.1              # 生成 configs/vklsvd_ur01.yaml
python scripts/build_sequences.py --config configs/yambda500m.yaml

# 2. 调好参数的 GBDT：验证集上 Optuna 搜参，最好的参数换 5 个种子重训
python scripts/gbdt_tuned.py --config configs/yambda500m.yaml --trials 40

# 3. 端到端模型，多种子
python scripts/finetune.py --config configs/yambda500m.yaml --inputs wide,seq --init scratch \
  --seeds 0,1,2,3,4 --tag v2 --set finetune.epochs=6 finetune.aux_weight=0.5 finetune.schedule=cosine

# 4. 种子集成 + 配对 bootstrap（按用户重采样）
python scripts/compare_multiseed.py --config configs/yambda500m.yaml --nn v2
```

`compare_multiseed.py` 打印三张表：单种子的均值 ± 标准差、种子集成对 GBDT 集成的差值和 95% 区间、
单种子逐个配对的胜负。"端到端 + GBDT 排名平均"那一行只是诊断，不算端到端赢。

端到端模型的选项（`--set` 覆盖）：

- `finetune.aux_weight=0.5`：多任务辅助目标，同时预测标签窗口内各指标总量和活跃天占比
  （只在训练切点上算，训练切点的标签窗口都在验证切点之前结束）；
- `finetune.schedule=cosine`：带预热的余弦学习率；
- `model.dropout`、`model.d_model`、`model.n_layers`、`model.n_heads`：模型大小；
- `train.amp=true`：在 NPU/GPU 上用 bf16。

## 910B 上要跑的两个规模

这台云端环境只有 4 核 CPU、15 GB 内存，端到端模型在 Yambda 上每秒约 900 个样本、在 VK 上每秒约 5000 个，
Yambda-5B 和 VK 全量放不下也跑不完，需要放到 8 张 910B 上。做法是**一张卡跑一个种子**，8 张卡同时跑 8 个种子，
不需要多卡并行训练；GBDT 在 CPU 上跑，线程数默认用满所有核。

机器要求：内存建议 512 GB 以上（VK 全量的宽表和日级表在 pandas 里要几十 GB），磁盘：Yambda-5B 原始文件 38 GB，
VK 全量原始文件约 449 GB，加上中间产物再留一倍。

### Yambda-5B

```bash
cd e2e
python scripts/prepare_yambda.py --size 5b --cutoff-stride 7        # 下载 38 GB，生成 configs/yambda5b_s7.yaml
python scripts/build_sequences.py --config configs/yambda5b_s7.yaml
python scripts/gbdt_tuned.py --config configs/yambda5b_s7.yaml --trials 60 &   # CPU，和下面 NPU 训练同时跑
bash scripts/run_seeds_npu.sh configs/yambda5b_s7.yaml big 8 -- --set train.amp=true \
  model.d_model=128 model.n_layers=4 model.n_heads=8 model.dropout=0.1 \
  finetune.epochs=8 finetune.batch_size=1024 finetune.aux_weight=0.5 finetune.schedule=cosine
wait
python scripts/compare_multiseed.py --config configs/yambda5b_s7.yaml --nn big
```

### VK-LSVD 全量

```bash
cd e2e
python scripts/prepare_vklsvd.py --subset full                       # 下载约 449 GB，生成 configs/vklsvd_full.yaml
python scripts/build_sequences.py --config configs/vklsvd_full.yaml
python scripts/gbdt_tuned.py --config configs/vklsvd_full.yaml --trials 40 \
  --warm-start outputs/vklsvd_ur01/gbdt_tuned/best_params.json &     # 用 10% 上调好的参数起步（有的话）
bash scripts/run_seeds_npu.sh configs/vklsvd_full.yaml big 8 -- --set train.amp=true \
  model.d_model=128 model.n_layers=4 model.n_heads=8 model.dropout=0.1 \
  finetune.epochs=6 finetune.batch_size=2048 finetune.aux_weight=0.5 finetune.schedule=cosine
wait
python scripts/compare_multiseed.py --config configs/vklsvd_full.yaml --nn big
```

先用小规模在 910B 上确认环境：`bash scripts/run_seeds_npu.sh configs/vklsvd_ur001.yaml npucheck 2 -- --set finetune.epochs=1 train.amp=true`，
两张卡各跑一个种子，日志在 `logs/npucheck_s*.log`。

`run_seeds_npu.sh` 用环境变量 `CHURNSEQ_DEVICE=npu:<卡号>` 把每个进程绑到一张卡；先等第 0 个种子把共用的预处理统计量写好再起其他卡。
