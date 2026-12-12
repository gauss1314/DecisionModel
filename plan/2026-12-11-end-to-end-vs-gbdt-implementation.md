# 端到端模型超越 GBDT：在 8 张 910B 上的实施方案

2026-12-11

## 这份方案要证明什么

你的瓶颈是：在几百字段的汇总宽表上，端到端 Transformer 和调好的 GBDT 打平。前一份调研的结论是，拉开差距的不是网络结构，而是**换输入（原始行为序列）+ 换训练方式（全量用户自监督预训练 + 与宽表分支联合端到端微调）**。

Yambda-5B 和 VK-LSVD 都不是电信数据，它们是音乐和短视频的推荐交互日志。所以这两个数据集在这里的作用不是"迁移一个模型"，而是**一个方法验证台**：用公开数据、在你自己的 8 张卡上，把"序列预训练 + 联合融合"这条路跑通，并在一个刻意模仿你现状（约 100 万用户 × 16 周 × 几百字段宽表）的协议下，证明它能稳定超过 GBDT。能迁到电信的是流程、预训练目标、融合结构、评估协议和昇腾上的工程配方；不能迁的是物品词表、嵌入权重、超参的具体取值和指标绝对值。

一个同样有价值的结果是：如果在这两个数据集上端到端也只能打平，那说明你的汇总方式已经接近信息上限，下一步该投的是更细的原始数据，而不是更大的模型。这个判断本身就省掉几个月。

## 一、两个数据集的真实情况

以下都来自 Hugging Face 上的数据卡、文件清单和原论文，访问日期 2026-12-11。我没有在本次会话里下载到数据，所以所有行级统计都列为第一步要你自己跑的 EDA，而不是我的结论。

### Yambda-5B（`yandex/yambda`，Apache-2.0）

| 项 | 值 |
| --- | --- |
| 规模 | 100 万用户、939 万曲目、47.9 亿次交互 |
| 事件类型 | listen（含 `played_ratio_pct`、`track_length_seconds`）、like、dislike、unlike、undislike |
| 时间 | 真实相对时间戳，5 秒分箱；基准代码里 `LAST_TIMESTAMP = 26000000` 秒，约 301 天 |
| 额外字段 | `is_organic`（算法推荐 0 / 自然发现 1）、曲目音频嵌入、专辑与艺人映射 |
| 格式 | flat（逐事件）与 sequential（按用户聚合成列表），各有 50m/500m/5b 三档 |
| 体积 | `flat/5b/multi_event.parquet` 38.2 GB；`sequential/5b/multi_event.parquet` 43.7 GB；`embeddings.parquet` 13.8 GB |
| 官方切分 | Global Temporal Split：训练 300 天、间隔 30 分钟、测试 1 天 |

**必须正视的一个偏差**：论文 3.3 节说，入选用户必须"在前 10 个月内至少有 10 次目标行为，且在随后一段时间内至少有 1 次行为"。也就是说，**数据集末尾不存在真正流失的用户**——凡是最后一个月彻底没动作的人，一开始就被筛掉了。所以标签窗口不能放在数据末尾，而且正例率会被系统性压低。处理办法见第二节。

好处是时间戳是秒级的，可以算出会话、时段分布、事件间隔——这恰好是最像话单的部分。时间戳是相对首个事件的偏移，所以"几点"只能恢复到一个全局常数偏移以内，但对特征来说够用（同一个用户群里 `timestamp % 86400` 是一致的）。

### VK-LSVD（`deepvk/VK-LSVD`，Apache-2.0）

| 项 | 值 |
| --- | --- |
| 规模 | 1000 万用户、1963 万短视频、约 407.7 亿次唯一交互（数据卡口径） |
| 时间 | 连续 6 个月，`week_00`–`week_24` 为 train、`week_25` 为 validation、`week_26` 为 test |
| 交互字段 | `user_id`、`item_id`、`place`(24)、`platform`(11)、`agent`(29)、`timespent`(0–255 秒)、`like`、`dislike`、`share`、`bookmark`、`click_on_author`、`open_comments` |
| 用户属性 | `age`(18–70)、`gender`、`geo`(80)、`train_interactions_rank` |
| 物品属性 | `author_id`、`duration`、64 维内容嵌入（分量有序，取前 n 维即近似原始余弦） |
| 体积 | 交互全量约 449 GB parquet；`item_embeddings.npz` 2.4 GB |
| 现成子集 | `subsamples/ur0.1`（100 万随机用户、40.7 亿交互）、`ur0.01`（10 万用户、4.1 亿）等 |

**三个工程细节**，都会直接影响你的管线：

1. **没有时间戳列**。只有周文件和文件内行序（论文说"跨文件和文件内都按时间排序"）。所以"周"就是天然的快照单位，这正好对上你 16 周宽表的结构，但你拿不到会话和时段特征。
2. **`subsamples/ur0.1` 里只有 `train/week_00`–`week_24` 和 `validation/week_25`，没有 `week_26`**。要用到第 26 周，得自己从全量 `interactions/test/week_26.parquet`（14.3 GB）按这 100 万个 `user_id` 过滤。
3. **行数口径不一致**：数据卡写 407.7 亿唯一交互，HF Dataset Viewer 对 train/val/test 三个 split 统计出 493.1 亿行。在你信任任何"人均事件数"之前，先自己数一遍。另外论文说"每个用户-物品对唯一，记录首次交互的参数"，所以这里没有重复曝光，和电信话单不同（同一号码会反复出现）。

论文（arXiv 2602.04567）没有说明这 1000 万用户是怎么选的，所以它可能有和 Yambda 类似的筛选偏差，只是没写出来。EDA 里要检查：末期零活跃用户占比是否明显低于中期。

### 为什么两个都用

它们互补，正好覆盖你场景的两半：

- **Yambda 给时间粒度**：秒级时间戳 → 会话切分、事件间隔、时段分布、重复播放率。这是话单、上网会话、APP 使用明细的类比。
- **VK-LSVD 给规模和结构**：1000 万用户、严格的周切分、人口属性、丰富的显式反馈和上下文维度（place/platform/agent 可以当作"渠道/终端/接入方式"）。

一个方法只在一个数据集上赢，不足以让你在真实数据上投入；在两个形态不同的数据集上都赢，才值得。

## 二、把它们改造成"离网类"任务

### 2.1 标签：用"沉寂"代替"离网"

两个数据集都没有销户动作，所以用**沉寂（dormancy）**：

- **主标签 `y_dormant`**：在预测期（predict window）内该用户的交互次数为 0。
- **辅标签 `y_decay`**：预测期活跃度相对观察期最后 4 周的周均值下降 ≥ 70%。这个更接近电信的"低值化/半离网"，而且正例多、方差小，适合调试管线。
- 建议两个都建，主结论用 `y_dormant`，`y_decay` 用来验证结论不是标签定义的偶然产物。

预测期长度：VK-LSVD 用 4 周，Yambda 用 28 天（两者口径一致）。如果 EDA 显示 `y_dormant` 正例率低于 1%，把预测期缩短到 2 周；高于 25%，拉长到 8 周。目标是落在 3%–15%，和典型月离网率一个量级。

**针对 Yambda 的筛选偏差**：标签窗口一定放在数据中段，不要贴着末尾。即使这样，"最后一个月至少 1 次行为"这个入选条件仍然会让一部分本该是正例的人消失。所以 EDA 第一件事就是画出"每 28 天窗口内零活跃用户占比"随时间的曲线：如果末尾几个窗口明显塌下去，那就把这些窗口全部排除在实验之外，并在报告里写明正例率被压低。VK-LSVD 做同样的检查。

### 2.2 时间切分：三折滚动，严格留间隔

一折的结构是：**16 周观察期 → 1 周间隔 → 4 周预测期**，共 21 周。VK-LSVD 一共 27 周，正好排得下三折：

| 折 | 观察期（宽表与序列） | 间隔 | 预测期（标签） |
| --- | --- | --- | --- |
| A | week 00–15 | 16 | 17–20 |
| B | week 02–17 | 18 | 19–22 |
| C | week 06–21 | 22 | 23–26 |

Yambda 用天：观察期 112 天、间隔 7 天、预测期 28 天，三折的观察期起点分别放在第 0、14、42 天，预测期因此落在第 119–147、133–161、161–189 天，全部远离数据末尾。

三条规矩：

1. **间隔那一周的数据既不进特征也不进标签**，它模拟你真实的"打分到触达"时延。
2. **预训练数据也要按折截断**：第 k 折的自监督预训练只能用该折观察期结束之前的事件。省掉这一步会凭空抬高所有深度模型，这是序列预训练最容易出的泄露。
3. **物品侧统计量（流行度排名、内容嵌入）也要按折算**。VK-LSVD 自带的 `train_interactions_rank` 是用全部 25 个训练周算的，用它做特征会把 C 折的未来信息漏进 A 折。要么自己按折重算，要么只用它做抽样、不进特征。

### 2.3 宽表：刻意复制你的现状

每个 `(user, week)` 算一组聚合特征，再把 16 周平铺成列，得到几百列——**也就是故意先把你现在的输入形态复现一遍**，这样 P0 的结论才和你手上的结论可比。

VK-LSVD 每周每用户建议约 45 列：

| 分组 | 字段 | 列数 |
| --- | --- | --- |
| 曝光与消费 | 曝光数、总观看秒数、人均单条观看秒、观看秒数中位数、看完率代理（`timespent/duration` 分桶占比 ×3）、去重视频数、去重作者数 | 9 |
| 显式反馈 | like/dislike/share/bookmark/click_on_author/open_comments 的计数与率 | 12 |
| 上下文结构 | place / platform / agent 各取 top-4 占比 + 其他占比 | 15 |
| 内容偏好 | 内容嵌入前 8 维的加权均值 | 8 |
| 流行度 | 物品 rank 的 log 均值、长尾占比（按折重算） | 2 |

16 周 × 45 ≈ 720 列，加 `age`、`gender`、`geo` 等静态列和若干环比列，大约 740 列，和你"几百个字段"的量级一致。

Yambda 每周每用户在此之上多出 Listen+ 数（`played_ratio_pct > 50`）、`is_organic` 占比、平均播放完成度、重复播放率、去重艺人/专辑数、艺人分布熵、会话数（间隔 > 30 分钟切分）、夜间时段占比、事件间隔中位数、音频嵌入前 8 维均值。约 50 列 × 16 周。

**这里要刻意做一个对照**：另外建一版"业务人员风格"的宽表，只保留最后 4 周明细 + 全期趋势/环比/比率这类人工特征。如果 GBDT 在这版上明显好于 16 周平铺版，那说明你现在的输入已经把时间信息编码进人工特征了，端到端要赢就得从原始序列里挖出人工特征没覆盖的东西——这会直接决定 P2 的预期收益。

### 2.4 序列：喂给端到端模型的原始输入

每个用户一条按时间排序的事件序列，每个事件是若干字段的组合：

- **物品标识**：不要建 1963 万 × d 的嵌入表。用两条路之一：(a) 把自带的内容嵌入（VK-LSVD 64 维、Yambda 音频嵌入）过一个可训练的线性投影；(b) 用 RQ-VAE 在内容嵌入上训一个 3 层 × 256 的码本，把每个物品变成 3 个 semantic ID token。推荐 (b)，因为它把超高基数 ID 压成小词表，而这正是你在电信侧要对小区 ID、APP ID、对端号码做的事情；顺带也避免了分片嵌入表带来的 all-to-all 通信（见第八节）。
- **事件类型**：VK-LSVD 用 6 个布尔反馈 + 观看时长分桶构造事件类型；Yambda 直接用 5 种 `event_type` + Listen+ 标记。
- **上下文**：VK-LSVD 的 place/platform/agent；Yambda 的 `is_organic`。
- **数值字段**：观看秒数、完成度、曲目长度，一律按分位数分桶成分类 token（PRAGMA 的做法），比直接喂浮点稳。
- **时间**：Yambda 用"距观察期结束的秒数"分桶 + 与上一事件的间隔分桶；VK-LSVD 只有周序号，就用"距观察期结束的周数"。

序列长度：按人均估算，VK-LSVD ur0.1 约 4000 事件/27 周 → 16 周约 2400；Yambda-5B 约 4800 事件/301 天 → 112 天约 1800。所以**上下文长度 2048、按近期截断**是合理起点（nuFormer 的基线也是 2048），并把 512 / 1024 / 2048 作为一条消融线——这条线同时告诉你"上下文给多长才够"，对真实话单很有参考价值。

### 2.5 存储与预处理算量

- VK-LSVD `ur0.1` 的 26 个周文件合计约 30 GB，加上从全量 test 周过滤出来的部分和元数据，约 35 GB。开发阶段先用 `ur0.01`（4.1 亿交互，约 3 GB）。
- Yambda `flat/5b/multi_event` 38 GB，开发阶段用 `flat/500m`（3.8 GB）。
- 两个数据集全量 + 中间产物，预留 **300 GB 本地盘**。
- 预处理用 Polars 的 streaming 引擎（两个数据集的官方示例都是 Polars），不要用 pandas 全量加载。宽表聚合是一次 group-by，在一台机器上几十分钟量级；序列构造输出成按用户分片的 parquet，训练时按分片流式读。
- **把宽表和序列固化成文件，别在训练循环里现算**。否则 NPU 大部分时间在等 CPU，你会把数据管线的瓶颈误判成模型不行。

## 三、P0：先把公平对比做对

目标不是赢，是**确认差距的真实来源**。在你现在的结论上，有四个常见的假差距来源，P0 就是逐一排除它们。

参赛模型（全部在 2.3 的宽表上）：

| 模型 | 实现 | 要点 |
| --- | --- | --- |
| LightGBM | `lightgbm` | Optuna 100 trials |
| CatBoost | `catboost` | Optuna 100 trials |
| XGBoost | `xgboost` | Optuna 100 trials |
| MLP-PLR | `rtdl_num_embeddings` + 自写 MLP | **数值特征必须过 PLR 嵌入**，这是深度模型追平 GBDT 的前提 |
| TabM | `yandex-research/tabm` | 参数高效集成，目前宽表上最强最稳的深度模型 |
| FT-Transformer | `rtdl_revisiting_models` | 作为"你现在的做法"的对照 |

四条必须做的检查：

1. **同等调参预算**。GBDT 和每个网络都给 100 trials，网络那边把"是否集成、集成几个"也算进搜索空间。预算不对等是最常见的假差距。
2. **数值预处理**。分位数变换 + PLR 嵌入 vs 直接标准化，单独跑一组对照。缺失值要显式给缺失标志位，而不是填 0——电信里"没开某业务"和"用量为 0"是两件事。
3. **泄露排查**。在这两个数据集上泄露风险低，但要确认物品侧统计量按折重算了（2.2 第 3 条）。
4. **互补性检验**。GBDT 与最佳网络的概率做简单平均。如果平均后明显好于两者，说明网络学到了不同的信号，值得往下做；如果网络远落后且平均无增益，先回去查 1–3。

**P0 的判定**：TabM 或 MLP-PLR 在三折上追平 GBDT（ΔAUC 的 95% 区间跨 0 即算追平），且平均集成有增益 → 进入 P1。若网络显著落后，停下来查预处理，不要加大模型。

## 四、P1：把 16 周当序列，而不是 16×F 列

这一步只换输入的组织方式，不引入新数据，成本低，先验收"时间结构本身值多少"。

做法：

1. 把每周的约 45 个字段按业务分组（曝光消费、显式反馈、上下文、内容偏好、流行度 5 组；电信侧对应套餐账务、语音、流量、终端合约、渠道触点、投诉服务、网络质量等 10–20 组）。
2. 每个 `(周, 组)` 的字段过 PLR 嵌入后投影成一个 token，得到 16 × G 个 token，再加静态属性 token 和一个 `[CLS]`。
3. **双轴注意力**：先在同一周内的组之间做注意力，再在同一组的 16 周之间做注意力，交替堆叠 L 次。对 16×5 = 80 个 token 做全注意力也不贵，但双轴在真实场景（G 到 20、T 到 52）下成本低一个量级，而且归纳偏置更对。
4. 加入"距今第几周"的相对位置编码，缺失周给显式掩码 token。

对照：只用最后 1 周 / 最后 4 周 / 全部 16 周，看时间信息的边际增量。

**P1 的判定**：序列版在三折上的 lift@5% 稳定优于 P0 最佳网络。如果没有增益，说明 2.3 的人工环比特征已经把时间结构吃掉了——这不是坏消息，它告诉你 P2 的收益必须来自周聚合之外的原始行为，而不是时间结构本身。

## 四点五、P1.5：宽表掩码预训练（第三版调研新增）

这一级是 2026-12-12 补进来的，依据是第三版调研（`research/2026-12-12-comprehensive-update.md` 第三节、第九节）里的 MaskTab（arXiv 2605.11408）：网商银行在 2500 个字段、平均缺失 49% 的信贷宽表上，用 1300 万无标签样本做掩码预训练，同为 500 个特征时比 XGBoost 高 0.007 AUC，蒸馏版高 0.026。它**只用宽表、不需要事件级数据**，所以排在 P1 和 P2 之前做，最可能最早看到稳定的增益信号。

为什么它可能有用：P0 和 P1 里的深度模型只从有标签的那部分用户学习，和 GBDT 站在同一条起跑线上。P1.5 先在**全部在网用户**的宽表上做无监督的掩码重建，学字段之间、周与周之间的结构，再到有标签样本上微调。这是 GBDT 结构上用不了的信息，和 P2 的理由相同，只是对象从事件流换成了宽表。

做法（脚本 `scripts/pretrain_masktab.py`）：

1. 每个字段一个 token。数值按分位数分 32 箱，箱边界只用预训练池拟合；每个"字段 × 箱"有自己的 embedding，再加字段 embedding 和一个 `[CLS]`。
2. 两个特殊 token：**缺失 token**（本来就没有值）和**掩码 token**（被遮住）。MaskTab 的消融里单项收益最大的就是缺失 token，所以缺失值一律保留，不填 0（和 2.3 的约定一致）。
3. 掩码重建：被遮住的位置预测原来的箱，"缺失"也是一个要预测的类。除了按 30% 随机遮字段，每行再有一半概率**整周遮住一周**，否则模型靠同一周的其它字段就能猜出来。
4. 微调是**双路**：离网分类和掩码重建共享主干，一起训（重建权重默认 0.5）；预训练过的主干用 0.3 倍学习率。
5. 每行 token 数固定等于字段数，shape 天然是静态的，昇腾上不需要分桶。

数据与防泄露：

- **预训练池**：VK-LSVD 上用比建模切片更大的子样本建宽表（例如建模用 `ur0.1`，预训练池用全量或更大的切片），模拟电信侧"200 万有标签、几千万在网用户"的比例。
- 测试折 C 的预训练池只能用观察期不晚于折 C 观察期末尾的宽表；折 C 自己的特征可以进池（打分时本来就有，标签不看），但分箱只用 `--fit-on` 指定的表拟合。
- 微调的用户切分和 `baselines_gbdt.py` 完全相同（同一个 `--seed`），测试用户一致，才能算 bootstrap 差值。

必须同时报两个标签：`y_dormant` 和 `y_decay`。公开数据集上的打平，主因是"距上次活跃多久"几乎等于沉寂标签；在 `y_dormant` 上 P1.5 也很难拉开差距，`y_decay`（预测期活跃度降到观察期三成以下）不直接等于 recency，更能看出 P1.5 有没有学到额外的东西。

消融（每项都对同一折、同一测试用户）：

| 对照 | 回答的问题 |
| --- | --- |
| 预训练 + 联合微调 vs 从零 + 联合微调 | 预训练值多少 |
| 联合微调（重建权重 0.5）vs 单路微调（0） | 双路训练值多少 |
| 线性探针：预训练主干 vs 随机主干 | 预训练表征本身学到了多少 |
| 预训练池 1 倍 vs 10 倍建模样本量 | 无标签数据量的边际收益 |
| 全部字段 vs GBDT 重要性前 N 个字段 | 和 MaskTab 的"500 vs 全部"对照，也决定蒸馏版的输入 |

**P1.5 的判定**：预训练版在三折中至少两折的 lift@5% 高于从零版，且相对 P0 最佳 GBDT 的 lift@5% 差值点估计不低于 0 → 把这个预训练宽表主干作为 P2 联合融合里宽表分支的初始化；如果已经满足 9.3 的判定，单独写一份结论，这就是"不需要事件数据也能赢"的证据。如果预训练和从零没有差别，说明宽表的结构已经被 GBDT 吃干净，P2 的收益只能来自事件流。

蒸馏（MaskTab-Distill 那一步）放到 P4：大模型在全部字段和全量无标签数据上训好后，蒸馏成只用前 N 个字段的小模型上线。

## 五、P2：全量用户自监督预训练 + 联合融合（主攻）

这是唯一在公开证据里真正拉开差距的路线：Nubank 的 nuFormer 在 1 亿用户上，只换宽表深度模型相对 LightGBM 是 −0.44% 到 +0.08% 的 AUC，加入交易序列预训练并联合训练后是 +1.25%，上线后离网降低 4.4%；Sber 的 CoLES 把内部零售离网 AUC 从 0.74 提到 0.76；Revolut 的 PRAGMA 在营销沟通增益上相对内部基线提升 163.7%（绝对值未公开）。

### 5.1 预训练

**数据**：该折观察期结束之前的**全部用户**的事件序列，包括没有标签的用户。这是 GBDT 结构上无法利用的信息，也是这条路线的全部理由。VK-LSVD ur0.1 是 100 万用户、约 24 亿事件（16 周口径）；要再大就上 `ur0.01` 之外的更大切片或全量。

**模型**：decoder-only Transformer，先小后大。

| 档 | 层数 | d_model | 头数 | 参数量（不含词表） | 用途 |
| --- | --- | --- | --- | --- | --- |
| S | 8 | 384 | 6 | 约 14 M | 管线调试 |
| M | 12 | 512 | 8 | 约 38 M | 主力 |
| L | 24 | 1024 | 16 | 约 300 M | 验证规模律 |

**目标（组合使用，各自带权重）**：

1. **下一事件预测**：预测下一个事件的 semantic ID（3 个码本各一个 softmax，词表 256，便宜）+ 事件类型 + 时长分桶。这是 nuFormer 的做法。
2. **掩码字段重建**：随机遮盖 15% 的事件内字段和 10% 的整周（VK-LSVD）或整天（Yambda），预测被遮盖字段的分位数桶。这是 PRAGMA 的做法，把回归变成分类更稳定。
3. **对比学习（CoLES）**：同一用户的两段随机时间窗为正样本、不同用户为负样本。CoLES 原论文在离网任务上用 GRU 编码器反而优于 Transformer，所以**把 GRU 编码器也作为一条消融线**，不要默认 Transformer 更好。
4. **辅助的严格适当评分规则**：这是从决策模型那边搬过来的——下游离网头加 Brier 辅助损失，把校准当一等公民，因为后面 P3 的期望利润计算直接依赖概率准不准。

### 5.2 联合融合（关键工程细节）

不是扔掉宽表，而是**把宽表作为一个分支并进端到端网络**：

```
事件序列 → 预训练 Transformer（LoRA 微调）→ 池化 → u_seq (d=256)
宽表      → PLR 嵌入 → DCNv2 交叉层 → w_tab (d=256)
                 concat → MLP → [离网头(BCE+Brier), 其他头]
```

整体端到端训练，序列底座用 LoRA（全量微调容易过拟合和灾难遗忘，nuFormer 明确这么说）。

必须做的两个对照，否则"端到端赢了"站不住：

- **后期融合**：把序列嵌入抽出来当特征喂给 GBDT。Nubank 的数字是联合融合 +1.25% vs 后期融合 +0.97%。如果你这边后期融合就追上了联合融合，那"端到端"的卖点只剩工程简洁，不是精度。
- **把序列嵌入也给 GBDT**：这是最诚实的那一刀。只有当联合融合的端到端模型**同时**打败"GBDT + 宽表"和"GBDT + 宽表 + 序列嵌入"，才算真的赢。

### 5.3 规模律检查

至少跑 S/M/L 三档 × 两档预训练数据量（25% / 100% 用户），画出下游 lift@5% 对参数量和数据量的曲线。如果曲线已经平了，继续加算力没意义，该去加数据种类；如果还在涨，你就有了向业务方要算力的依据。这条曲线本身就是你方案里最有说服力的一页。

**P2 的判定**：三折上 lift@5% 和 PR-AUC 都稳定优于两个 GBDT 对照，95% 区间不跨 0，且在两个数据集上都成立。

## 六、P3：从离网分数到挽留决策

这是决策模型思路最该落地的地方，但**在这两个公开数据集上做不出真正的增益建模**——它们没有随机对照的触达记录。要诚实地分开两件事：

**现在能做的（结构和管线）**：

- 多任务头：基线沉寂概率、各"处理"下的沉寂概率、未来活跃度档位（序数头：累积 sigmoid + 单调阈值）。一次前向输出全部，共享表示，这是决策模型"一次编码、多题并行"的直接类比。
- 用 Yambda 的 `is_organic` 当**准处理变量**（推荐驱动曝光 vs 自然发现）跑一遍 S/T/X-Learner，验证管线通、指标算得对。**这是管线测试，不是因果结论**：`is_organic` 是平台策略的结果，混淆严重。报告里必须这么写。
- 校准：温度缩放或等渗回归，验收看 ECE 和 Brier。
- 评估：Qini / AUUC、前 k% 增量、期望最大利润（EMP）。

**只能在你的真实数据上做的**：真正的增益模型需要随机对照组。参照是 Criteo 1398 万样本营销数据上，以 LightGBM 为基学习器的 S-Learner Qini 系数 0.376 最高，投放前 20% 用户拿到 77.7% 的增量转化。

**这是整个方案里交付周期最长的一项，所以要最早开始**：推动在下一轮挽留活动里保留 5%–10% 的随机不触达组。没有这个，P3 永远停在管线阶段。另外 Ascarza 2018 年在 *Journal of Marketing Research* 的结论值得在内部先讲一遍：按离网风险最高的人投放，效果可能不如按"对挽留措施的响应增益"投放——离网 AUC 再高也不直接等于挽留收益。

## 七、P4：蒸馏与上线形态

你说批量离线打分、对延迟和模型大小没限制，所以 P4 的优先级最低，但有两件事值得做：

1. **蒸馏作为诊断**：用大序列模型当教师，蒸馏出小网络，`L = BCE(y,p) + λ·KL(q_教师‖p)`，λ 从 0.5 起调（aiXdecision 的损失就是交叉熵加 0.5 倍 KL）。如果小学生几乎不掉点，说明教师学到的东西是可压缩的"知识"而不是记忆；如果掉很多，说明大模型的优势依赖容量，迁到电信时算力预算要留足。
2. **GBDT 作为影子模型**：上线后持续双跑对比，出现漂移时有回退方案。这也是给业务方的安全感。

## 八、在 8 张 910B 上怎么训

### 8.1 算力够不够：先算一遍

910B 单卡 64 GB HBM2e、1.6 TB/s 带宽、BF16 约 320 TFLOPS（厂商口径）。

**M 档（38 M 参数，上下文 2048，100 万用户）一个 epoch**：
tokens ≈ 100 万 × 2048 ≈ 20.5 亿；FLOPs ≈ 6 × 38e6 × 2.05e9 ≈ 4.7e17。
8 卡在 MFU 30% 下是 7.7e14 FLOP/s → 约 10 分钟/epoch；按变长序列场景更现实的 MFU 10% 算，约 30 分钟/epoch。预训练 10 个 epoch 在 **3–5 小时**。

**L 档（300 M 参数）**约为 8 倍，10 个 epoch 在 **1–2 天**。

显存：300 M 参数 BF16 权重 + fp32 Adam 状态约 4.6 GB，加激活（上下文 2048、每卡 batch 8、24 层、d=1024）在 64 GB 里很宽松。**所以不需要模型并行或流水并行，8 卡 DDP（HCCL）就够**。真正的瓶颈是数据管线和变长序列的算子效率，不是算力——这一点先认清，能省掉很多无用的并行工程。

### 8.2 软件栈：锁死一组版本

昇腾的 PyTorch 适配是 `torch_npu`，它和 PyTorch、CANN 是强绑定的。官方兼容表（`Ascend/pytorch` 的 `COMPATIBILITY.en.md`，访问于 2026-11-26）里的几行：

| TorchNPU 版本 | 包版本 | PyTorch | CANN |
| --- | --- | --- | --- |
| 26.2.0 | 2.14.0 | 2.14.0 | CANN 9.2.0 |
| 26.1.1 | 2.12.0.post2 | 2.12.0 | CANN 9.1.X |
| 26.0.0 | 2.10.0 | 2.10.0 | CANN 9.0.0 |
| 7.3.0 | 2.9.0 | 2.9.0 | CANN 8.5.0 |

支持的硬件里明确包含 **Atlas A2 训练系列**（也就是 910B）。Python 侧，PyTorch 2.10.0 支持 3.10–3.13。

建议：**选一组稳定组合（比如 PyTorch 2.9.0 + torch_npu 2.9.0 + CANN 8.5.0），全组人用同一个镜像，整个项目期间不动**。昇腾上版本错配的报错往往指向莫名其妙的算子，排查成本远高于少用几个新特性的损失。

### 8.3 代码要改的地方

```python
import torch
import torch_npu                      # 必须显式 import
from torch_npu.contrib import transfer_to_npu   # 可选：自动把 .cuda() 转到 npu

torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")         # 不是 nccl
device = torch.device(f"npu:{local_rank}")

with torch.autocast(device_type="npu", dtype=torch.bfloat16):
    ...
```

注意力用 `torch_npu.npu_fusion_attention` 替换 FlashAttention 的调用（这个算子的参数布局和限制条件请以你装的那版 CANN 文档为准，我在本次会话里打不开昇腾文档站，没能核实签名）。

### 8.4 已知的坑（有来源的部分）

华为自己的 TurboGR 论文（arXiv 2605.13433，在 910B1 64 GB 上做生成式推荐训练）报告了几个直接适用的结论：

- **变长序列是头号性能杀手**。padding 冗余加上向量化算子受限，让中小模型的 MFU 掉到 10% 以下。**对策：把序列长度分桶（比如 256/512/1024/2048 四档），每个 batch 内只放同一桶，保持静态 shape**。昇腾对动态 shape 远比 GPU 敏感。
- 他们的 jagged 融合算子在 8k 长度的 FuXi-long 上省了 70% 显存、延迟从 961 ms 降到 431 ms（2.2 倍）；jagged embedding lookup 前向快 6 倍、反向快 4 倍。这些是定制算子的收益，说明**原生实现的变长注意力和嵌入查表在昇腾上确实慢**。
- **分片嵌入表的 all-to-all 是扩展性瓶颈**，他们在规模上的分布式线性度一度低于 0.6。这正是 2.4 节推荐 semantic ID 的工程理由：小词表不需要分片，直接绕开这个问题。
- 动态负载均衡把设备间不均衡从 47% 降到 2.4% —— 说明按用户分片时每片的事件数要尽量均衡，别按 user_id 取模了就算完。

另外两件事：

- **GBDT 跑在 CPU 上**。8 张 NPU 对 LightGBM/CatBoost 没有帮助，基线训练吃的是服务器的鲲鹏 CPU。做 100 trials × 3 折 × 3 个 GBDT 的调参时，先在小切片上估一次单次训练耗时再排时间。
- 昇腾侧有面向推荐的 RecSDK / mxRec（支持把 TorchRec 的稀疏并行搬到 NPU）。如果后面真需要巨型嵌入表再评估，这次方案用 semantic ID 绕开了，所以不作为依赖。**我没能打开昇腾文档站核实它的具体能力，列在这里只是备选。**

### 8.5 必须做的性能基线

在写任何模型代码之前，先跑一个**算力体检**：固定 shape 的 Transformer 前反向，测实际 TFLOPS 和 MFU；然后换成变长+padding，再测一次。两个数字的差距就是你在数据管线上该投多少工程的依据。用 `torch_npu.profiler` 导出算子级耗时，目标是矩阵类算子占比 40% 以上、step 时间稳定（抖动 < 10%）。这个体检半天能做完，但能避免几周的方向性错误。

## 九、评估、判定标准与消融阶梯

### 9.1 指标

- **排序**：AUC、PR-AUC
- **头部**（最接近业务，离网营销只触达头部）：lift@1% / 5% / 10%、recall@top-k
- **校准**：Brier、ECE（P3 的期望利润计算依赖它）
- **决策**（仅在有对照组时）：Qini / AUUC、前 k% 增量、EMP

主指标用 **lift@5%**，不用 AUC。整体 AUC 的差异可能完全不反映头部差异，而你只触达头部。

### 9.2 显著性

每折按用户 bootstrap 1000 次，报告 Δ 指标的 95% 置信区间。正例少的时候，0.002 的 AUC 差通常不显著——先算区间，再谈输赢。

### 9.3 "彻底打败 GBDT"的判定标准

建议把标准定成同时满足：

1. 在 **3 个滚动折**上，lift@5% 相对最佳 GBDT 提高 **≥ 5%**（相对），且 95% 区间不跨 0；
2. 在 **两个数据集**上都成立；
3. 同时打败"GBDT + 宽表"和"**GBDT + 宽表 + 序列嵌入**"；
4. AUC 不低于 GBDT（允许持平，因为主指标是头部）。

作为参照：在大规模用户数据上相对调好的 GBDT 取得约 1% 的相对 AUC 提升，公开案例里已被视为显著成果，并带来几个百分点的业务改善（Nubank 离网 −4.4%）。所以上面第 1 条按 lift@5% 定 5%，比按 AUC 定要务实。

### 9.4 消融阶梯

最终报告必须给出这条完整的阶梯，每一级一行，这才叫"支撑后续方案"：

| 级 | 配置 | 回答的问题 |
| --- | --- | --- |
| 0 | GBDT + 16 周平铺宽表 | 你现在的基线 |
| 0' | GBDT + 人工趋势特征宽表 | 人工特征值多少 |
| 1 | TabM / MLP-PLR + 宽表 | 深度模型在宽表上能否追平 |
| 1.5 | 宽表掩码预训练 + 联合微调（P1.5） | 不用事件数据时，无标签用户的宽表值多少 |
| 2 | 双轴序列模型（16 周 token） | 时间结构值多少 |
| 3 | 事件序列模型，不预训练 | 原始粒度值多少 |
| 4 | + 自监督预训练 | 预训练值多少 |
| 5 | + 联合融合宽表分支 | 融合方式值多少 |
| 5' | GBDT + 宽表 + 序列嵌入（后期融合） | 端到端是否真的必要 |
| 6 | 规模律：S / M / L × 数据量 | 继续投算力还是投数据 |

## 十、阶段与决策门

你说没有固定时间表、重点是做出效果，所以这里按**工作量和决策门**排，不按日历。括号里是单人投入的粗略量级。

| 阶段 | 产出 | 决策门 |
| --- | --- | --- |
| **0. 环境与体检**（3–5 天） | 锁定版本镜像；8 卡 DDP 跑通；固定 shape 与变长 shape 的 MFU 两个数字 | 固定 shape MFU ≥ 25%。达不到就先解决环境，不要往下走 |
| **1. 数据与 EDA**（1–2 周） | 两个数据集落地；零活跃用户占比随时间的曲线；标签正例率；人均事件数（自己数，别信数据卡） | 正例率落在 3%–15%；筛选偏差可量化。否则调整预测期或排除受污染的窗口 |
| **2. P0 公平对比**（1–2 周） | 三折 × 6 个模型 × 两个数据集的表；平均集成的互补性 | TabM 追平 GBDT 且平均有增益 → 继续；否则回查预处理 |
| **2.5 P1.5 宽表掩码预训练**（2 周） | 预训练宽表主干；五组消融；两个标签的结果 | 预训练稳定好于从零 → 作为 P2 宽表分支的初始化；已满足 9.3 → 单独出结论；没差别 → P2 的收益只能来自事件流 |
| **3. P1 序列化宽表**（2 周） | 双轴注意力模型；上下文长度消融 | 有稳定增益 → 继续；无增益 → 直接跳到 P2（结论是时间结构不值钱，原始粒度才值钱） |
| **4. P2 预训练 + 融合**（4–6 周） | 预训练底座 S/M/L；联合融合模型；完整消融阶梯 | 达到 9.3 的四条判定 → 这条路成立，开始迁移到真实数据；否则进入"信息上限"结论 |
| **5. P3 决策头**（2–3 周，与 4 并行） | 多任务头 + 校准 + 增益管线（用准处理变量验证） | 管线跑通、指标算对。真因果结论等真实数据的对照组 |
| **6. 迁移设计**（1–2 周） | 面向你真实数据的方案：业务域分组、事件词表、semantic ID 方案、预训练目标、算力预算 | — |

**与阶段 0 同时启动、不占算力的一件事**：推动下一轮挽留活动保留 5%–10% 随机不触达组。它决定 P3 能不能从管线变成结论，而且周期最长。

## 十一、风险与未核实之处

**数据风险**

- Yambda 的用户筛选条件（前 10 个月 ≥10 次行为、之后 ≥1 次行为）让末期不存在真流失用户。已在 2.1 给出处理办法，但正例率被压低这件事会贯穿全程，报告里要反复写明。
- VK-LSVD 的用户选择规则论文没说，可能有同类偏差而不可见。
- VK-LSVD 的行数口径不一致（数据卡 407.7 亿 vs Viewer 493.1 亿），所有人均统计量先自己数。
- VK-LSVD 每个用户-物品对唯一、只记首次交互，和电信话单的反复出现不同，会影响"重复行为"类特征的可迁移性。
- 许可：两个数据集都是 Apache-2.0，但 Yambda 的数据卡写明"exclusively for scientific and research purposes"。用它做方法验证没问题；**任何由它衍生出的权重或产物进生产环境之前，让法务看一眼**。

**迁移风险**

- 推荐物品 ≠ 电信事件。能迁的是管线、预训练目标、融合结构、评估协议、昇腾配方；不能迁的是物品嵌入、词表、超参取值、指标绝对值。
- 这两个数据集的人均事件数（约 4000）可能高于你的真实场景。如果电信侧人均事件少一个数量级，预训练的收益会打折。阶段 6 要先估一遍你真实数据的人均事件数。
- 你的真实事件级数据只保留 22 周（2026-12-12 确认）。这放不下本方案里"16 周观察 + 1 周间隔 + 4 周预测"再滚动三折的设计，真实数据上的切分改成 8 周事件窗口加一个时间外测试折，详见 `plan/2026-12-11-telecom-migration-design.md` 的"22 周保留期下的时间切分"。P1.5 只用宽表，不受这个限制。

**工程风险**

- 变长序列在昇腾上的效率（见 8.4）是最可能拖慢整个项目的一项。对策是序列分桶 + 提前做 8.5 的体检。
- 数据管线如果不固化成文件，会把 NPU 利用率低误判成模型问题。

**我没能核实的部分**

- `npu_fusion_attention` 的参数布局和限制：昇腾文档站需要 JavaScript，本次会话打不开，请以你装的那版 CANN 文档为准。
- RecSDK / mxRec 的具体能力同上，仅列为备选。
- 910B 的 320 TFLOPS BF16、1.6 TB/s 带宽是厂商口径的二手整理（evokernel 规格页，页面自己标注"除标记为 measured 的以外都是厂商声称"），**不是实测**。第八节的时间估算因此只是数量级参考，真实数字要等 8.5 的体检。
- 两个数据集的所有行级统计（人均事件数、正例率、序列长度分布）我都没能跑——本次会话下载不到 HF 的数据文件。文中的人均数字都是用"总交互数 ÷ 用户数"推的，列为待验证。
- TurboGR 的加速数字是华为自报，且是在生成式推荐模型（HSTU、FuXi）上测的，不是在你这种结构上。

## 十二、代码骨架

### 12.1 VK-LSVD：标签 + 周宽表

```python
import polars as pl

WEEKS = [f"VK-LSVD/subsamples/ur0.1/train/week_{i:02}.parquet" for i in range(25)]
WEEKS += ["VK-LSVD/subsamples/ur0.1/validation/week_25.parquet"]
# week_26 需自行从全量 interactions/test/week_26.parquet 按 user_id 过滤

def week_features(path: str, week_idx: int, items: pl.LazyFrame) -> pl.LazyFrame:
    df = pl.scan_parquet(path).join(items, on="item_id", how="left")
    return (
        df.group_by("user_id").agg([
            pl.len().alias("imp"),
            pl.col("timespent").sum().alias("ts_sum"),
            pl.col("timespent").mean().alias("ts_mean"),
            pl.col("timespent").median().alias("ts_med"),
            # 看完率代理：观看秒数 / 视频时长
            (pl.col("timespent") / pl.col("duration").clip(1)).mean().alias("compl_mean"),
            pl.col("item_id").n_unique().alias("n_items"),
            pl.col("author_id").n_unique().alias("n_authors"),
            pl.col("like").sum().alias("n_like"),
            pl.col("dislike").sum().alias("n_dislike"),
            pl.col("share").sum().alias("n_share"),
            pl.col("bookmark").sum().alias("n_bookmark"),
            pl.col("click_on_author").sum().alias("n_author_click"),
            pl.col("open_comments").sum().alias("n_comments"),
            # 上下文结构：各取 top-k 占比
            *[(pl.col("place") == p).mean().alias(f"place_{p}") for p in TOP_PLACES],
            *[(pl.col("platform") == p).mean().alias(f"plat_{p}") for p in TOP_PLATFORMS],
        ])
        .with_columns(
            (pl.col("n_like") / pl.col("imp")).alias("like_rate"),
            (pl.col("n_dislike") / pl.col("imp")).alias("dislike_rate"),
        )
        .select(pl.all().name.suffix(f"_w{week_idx}"))
        .rename({f"user_id_w{week_idx}": "user_id"})
    )

def build_fold(obs_weeks, gap_week, pred_weeks, items):
    # 宽表：16 周平铺
    wide = None
    for k, w in enumerate(obs_weeks):
        f = week_features(WEEKS[w], k, items)
        wide = f if wide is None else wide.join(f, on="user_id", how="outer")

    # 标签：预测期内交互数为 0
    pred = pl.concat([pl.scan_parquet(WEEKS[w]).select("user_id") for w in pred_weeks])
    active = pred.group_by("user_id").agg(pl.len().alias("future_n"))

    out = (wide.join(active, on="user_id", how="left")
               .with_columns(pl.col("future_n").fill_null(0))
               .with_columns((pl.col("future_n") == 0).cast(pl.Int8).alias("y_dormant"))
               .drop("future_n"))
    return out.collect(engine="streaming")

# 折 A / B / C（见 2.2）
items = pl.scan_parquet("VK-LSVD/metadata/items_metadata.parquet").select(
    ["item_id", "author_id", "duration"])
fold_a = build_fold(range(0, 16), 16, range(17, 21), items)
fold_b = build_fold(range(2, 18), 18, range(19, 23), items)
fold_c = build_fold(range(6, 22), 22, range(23, 27), items)
```

注意：`how="outer"` 会让某周没活跃的用户在该周列上留 null —— **保留 null 并额外给缺失标志位，不要填 0**（和电信"没开某业务"同理）。

### 12.2 P1：双轴注意力

```python
import torch, torch.nn as nn

class TwoAxisBlock(nn.Module):
    """先在同一周内的业务组之间做注意力，再在同一组的 T 周之间做注意力。"""
    def __init__(self, d, nhead):
        super().__init__()
        self.group_attn = nn.TransformerEncoderLayer(d, nhead, 4 * d,
                                                     batch_first=True, norm_first=True)
        self.time_attn  = nn.TransformerEncoderLayer(d, nhead, 4 * d,
                                                     batch_first=True, norm_first=True)

    def forward(self, x):                       # x: (B, T, G, d)
        B, T, G, d = x.shape
        x = self.group_attn(x.reshape(B * T, G, d)).reshape(B, T, G, d)
        x = x.transpose(1, 2).reshape(B * G, T, d)
        x = self.time_attn(x).reshape(B, G, T, d).transpose(1, 2)
        return x

class WideSeqModel(nn.Module):
    def __init__(self, group_dims, T=16, d=256, nhead=8, depth=4, n_static=16):
        super().__init__()
        # 每个业务组的字段先过 PLR 嵌入（rtdl_num_embeddings.PiecewiseLinearEmbeddings），
        # 再投影成该组的一个 token；group_dims 是每组 PLR 输出后的维度
        self.proj = nn.ModuleList([nn.Linear(dim, d) for dim in group_dims])
        self.week_pos = nn.Parameter(torch.zeros(T, 1, d))
        self.blocks = nn.ModuleList([TwoAxisBlock(d, nhead) for _ in range(depth)])
        self.static = nn.Linear(n_static, d)
        self.head = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, d),
                                  nn.GELU(), nn.Linear(d, 1))

    def forward(self, groups, static):          # groups: list[(B, T, dim_g)]
        x = torch.stack([p(g) for p, g in zip(self.proj, groups)], dim=2)  # (B,T,G,d)
        x = x + self.week_pos.unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        pooled = x.mean(dim=(1, 2))
        return self.head(torch.cat([pooled, self.static(static)], dim=-1)).squeeze(-1)
```

### 12.3 P2：预训练损失与联合融合

```python
class PretrainLoss(nn.Module):
    """1) 下一事件预测  2) 掩码字段重建  3) CoLES 对比  —— 三项加权"""
    def __init__(self, w_next=1.0, w_mask=1.0, w_coles=0.3, tau=0.1):
        super().__init__()
        self.w_next, self.w_mask, self.w_coles, self.tau = w_next, w_mask, w_coles, tau
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, out, batch):
        # 下一事件：3 个 semantic ID 码本 + 事件类型 + 时长桶，各 256 以内的 softmax
        l_next = sum(self.ce(out[f"next_{k}"].flatten(0, 1), batch[f"next_{k}"].flatten())
                     for k in ("sid0", "sid1", "sid2", "etype", "tsbin"))
        # 掩码重建：被遮盖字段的分位数桶
        l_mask = sum(self.ce(out[f"mask_{k}"].flatten(0, 1), batch[f"mask_{k}"].flatten())
                     for k in batch["masked_fields"])
        # CoLES：同一用户的两段随机窗口为正样本，批内其他用户为负样本
        z1 = nn.functional.normalize(out["view1"], dim=-1)
        z2 = nn.functional.normalize(out["view2"], dim=-1)
        logits = z1 @ z2.T / self.tau
        l_coles = self.ce(logits, torch.arange(len(z1), device=z1.device))
        return self.w_next * l_next + self.w_mask * l_mask + self.w_coles * l_coles

class JointFusion(nn.Module):
    """序列底座（LoRA）+ 宽表分支（PLR→DCNv2），拼接后整体端到端训练。"""
    def __init__(self, seq_encoder, tab_branch, d_seq, d_tab, n_tasks=1):
        super().__init__()
        self.seq_encoder = seq_encoder          # 已预训练；只训 LoRA 参数
        self.tab_branch = tab_branch            # PLR 嵌入 + DCNv2 交叉层
        self.head = nn.Sequential(
            nn.LayerNorm(d_seq + d_tab),
            nn.Linear(d_seq + d_tab, 256), nn.GELU(),
            nn.Linear(256, n_tasks))

    def forward(self, seq_batch, tab_x):
        u = self.seq_encoder(**seq_batch).pooled
        w = self.tab_branch(tab_x)
        return self.head(torch.cat([u, w], dim=-1))

def loss_with_brier(logit, y, lam=0.3):
    """下游离网头：BCE 加 Brier 辅助项，把校准当一等公民（P3 的期望利润依赖它）。"""
    p = torch.sigmoid(logit)
    return nn.functional.binary_cross_entropy(p, y) + lam * ((p - y) ** 2).mean()
```

### 12.4 序列长度分桶（昇腾上保持静态 shape）

```python
BUCKETS = (256, 512, 1024, 2048)

class BucketedSampler(torch.utils.data.Sampler):
    """同一个 batch 内只放同一长度桶的用户，避免动态 shape 与 padding 冗余。"""
    def __init__(self, lengths, batch_size, seed=0):
        self.bs, self.seed = batch_size, seed
        self.by_bucket = {b: [] for b in BUCKETS}
        for i, n in enumerate(lengths):
            b = min((x for x in BUCKETS if n <= x), default=BUCKETS[-1])
            self.by_bucket[b].append(i)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        batches = []
        for idxs in self.by_bucket.values():
            idxs = [idxs[i] for i in torch.randperm(len(idxs), generator=g)]
            batches += [idxs[i:i + self.bs] for i in range(0, len(idxs), self.bs)]
        for i in torch.randperm(len(batches), generator=g):
            yield from batches[i]
```

### 12.5 8 卡启动与算力体检

```bash
# 锁定一组版本，全组同一镜像
# PyTorch 2.9.0 + torch_npu 2.9.0 + CANN 8.5.0（见 8.2）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_LAUNCH_BLOCKING=0      # 调试报错时临时设 1，定位真实出错算子

torchrun --nproc_per_node=8 --master_port=29500 pretrain.py \
  --data /data/vk_lsvd/ur0.1/sequences \
  --model-size M --ctx 2048 --bucketed-batching \
  --bf16 --grad-accum 4 --epochs 10
```

```python
# bench_npu.py —— 8.5 的算力体检，半天跑完，先做再写模型
import torch, torch_npu, time

def bench(model, batch, iters=50, warmup=10):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for i in range(warmup + iters):
        if i == warmup:
            torch.npu.synchronize(); t0 = time.perf_counter()
        with torch.autocast(device_type="npu", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters

# 跑两次：固定 shape vs 变长+padding；两者的差距就是数据管线该投多少工程的依据
# MFU = 6 * N_params * tokens_per_step / step_time / 320e12
with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./prof")) as prof:
    bench(model, fixed_batch, iters=10, warmup=3)
# 目标：矩阵类算子占比 > 40%，step 时间抖动 < 10%
```

## 十三、来源

**数据集**

- [yandex/yambda 数据卡（Hugging Face）](https://huggingface.co/datasets/yandex/yambda)
- [Yambda-5B 论文（arXiv 2505.22238）](https://arxiv.org/abs/2505.22238) —— 用户筛选规则见 3.3 节，评估协议见 4.1 节
- [Yambda 基准代码 `constants.py`（LAST_TIMESTAMP、切分常量）](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/yambda/constants.py)
- [Yambda 时间切分实现 `timesplit.py`](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/yambda/processing/timesplit.py)
- [deepvk/VK-LSVD 数据卡（Hugging Face）](https://huggingface.co/datasets/deepvk/VK-LSVD)
- [VK-LSVD 论文（arXiv 2602.04567，WWW '26）](https://arxiv.org/abs/2602.04567)

**端到端模型与 GBDT**

- [nuFormer：Your Spending Needs Attention（Nubank，2025-07）](https://arxiv.org/html/2507.23267v1) —— 联合融合 +1.25%、后期融合 +0.97%、LoRA 微调、上下文 2048
- [CoLES（Sber，SIGMOD 2022）](https://arxiv.org/pdf/2002.08232) 与 [pytorch-lifestream 实现](https://github.com/dllllb/pytorch-lifestream)
- [Inside PRAGMA（Revolut，2026-04 解读）](https://philippdubach.com/posts/inside-pragma-revoluts-foundation-model-for-banking/)
- [TabReD（Rubachev 等，ICLR 2025）](https://arxiv.org/abs/2406.19380)
- [TabM（Gorishniy 等，ICLR 2025）](https://arxiv.org/abs/2410.24210)
- [数值特征嵌入（Gorishniy 等，NeurIPS 2022）](https://arxiv.org/abs/2203.05556)

**增益建模**

- [Retention Futility（Ascarza，JMR 2018）](https://econbiz.de/Record/retention-futility-targeting-high-risk-customers-might-be-ineffective-ascarza-eva/10011819660)
- [UpliftBench（arXiv，2026）](https://arxiv.org/html/2604.06123)

**昇腾**

- [Ascend/pytorch 兼容性表 COMPATIBILITY.en.md](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)（访问于 2026-11-26）
- [TurboGR：Ascend NPU 上的生成式推荐训练系统（Huawei，arXiv 2605.13433）](https://arxiv.org/pdf/2605.13433)
- [Ascend 910B 规格整理（evokernel，厂商口径）](https://evokernel-specs.pages.dev/en/hardware/ascend-910b/)

**前一份调研**

- 本仓库 `research/2026-12-11-decision-models-telecom-deep-dive.md`
