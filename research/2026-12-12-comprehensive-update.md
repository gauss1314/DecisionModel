# 决策模型与电信离网预测：全面补充检索（第三版）

截至 2026-12-12。本文是对两份旧报告的补充，不替代它们：

- 第一版：`research/2026-12-11-decision-models.md`（决策模型产品对比）
- 第二版：`research/2026-12-11-decision-models-telecom-deep-dive.md`（实现原理、为何难胜 GBDT、P0–P4 实验方案）

可信度标记：**[同行评审]** 会议或期刊论文；**[预印本]** arXiv 未评审；**[自报]** 厂商或作者自己公布、未见独立复现；**[二手]** 媒体转述，我没读到原始材料；**[推断]** 我的判断。所有来源访问于 2026 年 12 月，部分页面是检索工具返回的存档副本。我没有用你的数据做任何实验。

## 摘要

这次补搜最重要的五个发现：

1. **宽表本身也能预训练，而且已经有赢 XGBoost 的工业证据。** 网商银行的 MaskTab（2026-05）在 2500 个字段、平均缺失 49% 的信贷宽表上，用 1300 万无标签样本做掩码预训练，时间切分测试 AUC 0.7584，XGBoost 0.7080（但两者用的字段数不同，公平对比见第三节）。这条路不需要原始事件序列，你现有的宽表就能做，是旧版方案里缺的一级。
2. **电信独有的信号是通话关系图和网络体验数据。** 比利时运营商 100 万预付费用户的研究里，在通话图上做 GraphSAGE，AUC 0.794，对比只用本地特征的随机森林 0.709；华为诺亚和苏大在国内某大型运营商 200 万预付费用户上发现，加入 OSS（网络侧）数据比换模型收益更大，PR-AUC 提升约 15%。旧版只谈了序列，没谈图和网络侧数据。
3. **决策模型新增 8 个以上，但独立评测显示“有标签时微调小模型更准”。** 新出现的有 Liquid d1.2（AA 榜首 75 分）、Perplexity Decider v1.3、AWS Strands Decider v2、阿里云百炼 decision-model、上海 AI 实验室 Intern-Decision 等。德州州立大学的对比实验里，微调的 DeBERTa-v3-large 在有标签任务上 0.793，高于 Jev 的 0.732。你有 200 万带标签用户，决策模型不该当主模型。
4. **表格基础模型扩到千万行，但大数据上还没有独立证据。** Prior Labs 的 TabPFN-4（2026-12-01，只有 API）宣称一次读 1000 万行；INRIA 的 TabICLv2 开源、可跑百万行。TabArena 仍只覆盖 25 万行以下，所以“大数据上赢 GBDT”目前只有厂商自报。
5. **挽留增益建模在真实运营商数据上不一定赢。** Orange Belgium 公开的真实随机对照挽留数据（11,896 人）上，普通响应模型的 AUUC 不低于增益模型；腾讯金融科技重测 13 个深度增益模型，没有一个稳定领先。增益建模仍是对的方向，但要有随机对照组和稳定性检查，不能指望换模型就赢。

## 与旧版相比新增了什么

| 方面 | 旧版覆盖 | 本版新增 |
| --- | --- | --- |
| 决策模型产品 | Jev、OpenAI、aiXdecision 等约 15 个 | Liquid d1.2、Perplexity Decider v1.3、Strands Decider 2B 与 v2、阿里云百炼 decision-model、Intern-Decision、StartLux-Decision 论文、Karpo、微软 1.1 正式版；两篇独立评测 |
| 决策智能平台 | 无 | Pega CDH（BT 案例）、SAS（IDC 2026 领导者）、中科闻歌 Decitron；GSMA 2026 中国运营商案例集里没有离网案例 |
| 表格基础模型 | TabPFN-3/3.5、TabICL | TabPFN-4、TabICLv2、LimiX-2、许可与规模核对、OmniTabBench、离网专项基准 |
| 宽表预训练 | 无 | MaskTab（掩码预训练＋缩放律＋蒸馏） |
| 关系与图 | 无 | 电信通话图 GraphSAGE、RelBench、KumoRFM-2、简单基线研究、蚂蚁国际三模态模型 |
| 电信一手案例 | Polas（5 万行） | 华为诺亚 SIGMOD 2015（200 万用户＋OSS）、诺基亚贝尔实验室（数千万用户、800 特征）、BT |
| 行为序列 | CoLES、nuFormer、PRAGMA（二手） | PRAGMA 原论文、LLM4ES、EBES、INTENT、BehaveGPT 缩放律、AmEx 竞赛（与你的 16 周宽表形状最像） |
| 增益与决策 | Ascarza、UpliftBench | Orange Belgium 真实挽留数据、DUMOM 深度增益基准、美团 DFCL、稳定性研究 |
| 混合方法 | 蒸馏、残差 | NSR-Boost、LLM-Boost／PFN-Boost |
| 评估陷阱 | 时间切分、泄露 | IBM Telco 基准审计（过采样泄露、成本最优阈值） |
| 开源与数据集 | pytorch-lifestream | 12 个开源库、9 个公开数据集 |
| 实验方案 | P0–P4 | 新增 P1.5（宽表预训练）和图分支，修订 P0、P3 |

## 一、决策模型：新产品和独立评测

### 1.1 新增产品

| 模型 | 开发方 | 时间 | 形态 | 要点 | 可信度 |
| --- | --- | --- | --- | --- | --- |
| d1.2 / d1.2-ultra | Liquid AI | 2026-11-16 | 托管 API，可下载的 d1 权重为自有许可 | AA Decision Index v2.1 上 d1.2-ultra 75 分，为榜首；支持文字、图片、音频；13 个基准 22,505 题上校准误差 0.8 个点（Jev 1.14 为 2.7）；每百万输入 0.02／0.042 美元 | [自报] |
| Decider v1.3 / Flash v1.3 | Perplexity | 2026-11-13 | Apache-2.0 开放权重＋API | 底座 Qwen3.8-27B，Flash 版基于 Qwen3.5-4B 并从大模型蒸馏；新增 Locate 题型，返回文本片段的起止位置；63 个分类任务平均 91.6% | [自报] |
| Strands Decider 2B → v2 | AWS Strands Labs | 2026-10-01；v2 于 2026-11-23 | v2 为 Apache-2.0 | 初版基于 Qwen3.5；v2 改用 Gemma 4，2B 到 31B，并改为双向注意力，多个问题复用同一份状态编码；31B 六项公开基准平均 82.1，校准误差 0.027 | [二手] |
| decision-model（稳定版） | 阿里云百炼 | 预览版 2026-11-25；稳定版 2026-12-03 | 托管 | 上下文 268,288 token；北京区约 0.30 元／百万输入 token；HiRoute 86 条工程路由测试“三问”形式 96.15%，与 Jev 1.14 持平，高于 OpenAI 的 89.42% | [自报] |
| Intern-Decision | 上海人工智能实验室 | 2026-09-29（报道日期） | 开源，0.8B、2B、4B | 把决策当作单次预填充的掩码预测；4B 在 RTX 4090 上约 44 毫秒／次；JevBench-hard 校准后 Brier 0.550，Jev 0.595 | [二手] |
| StartLux-Decision | StartLux、港大、南科大等 | 2026（arXiv 2610.17309） | 权重 CC BY-NC-4.0 | 0.8B–27B；Instant 版一次前向出概率、全注意力层改成双向；AutoThink 版在最高概率低于 0.9 时先推理再融合；提出 RLCD² 和“按部署策略校准”。aiXdecision 的教师就是它的 27B 版 | [预印本] |
| Karpo Decision 4B / 12B | MachinePulseAI | 2026 | Hugging Face 开放权重 | 第一版报告提到它在 Decision Index 0.4.1 上与 aiXdecision 接近；没查到技术报告 | 只查到模型页 |
| Microsoft-Decision-1.1 | 微软 | 2026-11-17 正式可用 | 托管 | 新增图片输入；AA v2.1 67.8 分（第一版写的“约 68 分”现已有来源） | [二手] |
| Celeris-1.1 Decision | Celeris | 2026-11-05 | 托管 | 每百万输入 0.004 美元，AA 62 分，约 61 毫秒 | [二手] |

另有社区模型 Kev（0.8B／4B／9B）、Laya（编码器）、H2O-Lightning-4B、this-that-model-1.0，出现在独立评测里，开发方信息不全。

### 1.2 实现原理的新证据

- **双向注意力成了共识**：StartLux Instant 和 Strands v2 都把因果注意力换成双向，让状态里每个 token 都能看到全部输入，再对多个问题复用同一份编码。这和 BERT 式编码器的思路一致，也解释了为什么 Laya 这类纯编码器也能做决策模型。[预印本／二手]
- **“先直觉、不确定再推理”**：StartLux AutoThink 在最高选项概率低于 0.9 时生成最多 4096 token 的推理，再按 75%：25% 融合推理后和推理前的分布。对应到你的业务，就是“模型分数不确定的用户再走更贵的模型或人工”。
- **RLCD²**：奖励是推理前后“决策加权的适当评分”的变化量，加软长度惩罚，用冻结参考模型防漂移。9B 模型推理按时结束的比例从 45.9% 升到 93.9%。[预印本]
- **按部署策略校准**：不是对全体样本校准，而是对实际会被选中、被路由的那部分样本校准。在 184 个设置里把置信度和准确率的差距压到 ±2.7 个点，但分布偏移下仍有最多 6.1 个点的过度自信。[预印本] 这一点对你的挽留名单很有用：你只触达头部 5%，就应该在头部 5% 上校准，而不是全体。

### 1.3 独立评测（第一版没有）

- **Rafe、Das（德州州立大学，arXiv 2610.00346）**：有标签时，微调的 DeBERTa-v3-large（不到 5 亿参数）在类型化决策任务上 0.793，Jev 1.13 为 0.732；在 CLINC-150 意图分类上 0.953 对 0.913，多个任务差异显著。没有标签时 Jev 在决策模型里最准。[预印本]
- **TypedBench（DFKI、帝国理工、Mila，arXiv 2610.11392）**：没有任何模型在所有问题上都校准好，偏差方向还会随问题变化；换个说法问同一件事，托管模型的准确率从 0.708 到 0.946，波动 24 个点；在代价不对称时，直接按概率向量做决策有时比只取最高选项还差。[预印本]

**对你的含义**：这两篇印证了第二版的判断。你有 200 万带标签用户，监督模型应当胜过任何零样本决策模型。决策模型在你这里的合理位置是处理文本类原始数据（客服工单、投诉、通话转写），把结果变成特征或标签，而且要先拿少量标注和微调小编码器比一比。

### 1.4 决策智能平台与电信行业方案

这些是“业务决策平台”，和上面的“决策模型”不是一个东西，但你做营销挽留会遇到。

| 产品 | 时间 | 与你相关的内容 | 可信度 |
| --- | --- | --- | --- |
| Pega Customer Decision Hub | PegaWorld 2026（2026-06-11） | BT Business 用宽带离网倾向模型＋实时决策引擎给坐席、邮件、网站推送个性化产品和价格；称竞争对手造成的离网降低 6 个百分点、续约率提升 1.9% | [自报] |
| SAS Intelligent Decisioning | 2026-09 | 被 IDC MarketScape 2026 决策智能平台评为领导者（IDC #US54118426）；摘要里没列出其他厂商 | [二手] |
| 中科闻歌 Decitron 决策机 | 2026-06 | 定位是“推演”而不是打分，面向金融、宏观和政务；和电信离网关系不大 | [二手] |
| 国内运营商案例 | GSMA 2026-11 案例集 | 我读到的中国运营商案例只有中国联通的客服智能体和文旅推荐，没有离网或挽留案例；三大运营商的九天、星辰、元景公开材料也没找到用户行为基础模型的技术细节 | 已查，未找到 |

## 二、表格基础模型和基准：最新状态

### 2.1 规模和许可核对

| 模型 | 时间 | 规模上限 | 许可 | 可信度 |
| --- | --- | --- | --- | --- |
| TabPFN-4 | 2026-12-01 | 1000 万行上下文、一次前向；次二次复杂度；10M 行在一张 RTX PRO 6000 上约 38 分钟 | 只有 API；开放权重“计划 2027 年” | [自报]，单随机种子，部分速度为外推 |
| TabPFN-3.5 | 2026-09 | 100 万行、2 万特征（推荐约 6000） | 开放权重但非商用，商用要另签 | 官方文档 |
| TabICLv2 | arXiv 2602.11139，ICML 2026 | 约 2800 万参数；100 万行×500 特征 450 秒内（需磁盘卸载、50GB 显存） | 推理、预训练、合成数据代码开源 | [同行评审] |
| LimiX-2 | 2026-09-16，稳准智能 | 4 亿参数 | 权重非商用 | [自报] TabArena Elo 1935 |

TabPFN-4 在 Prior Labs 自己的 BeyondArena（10 万行以上）上报告 XGBoost 1168 Elo、TabPFN-4 1560 Elo，但这是厂商自测，且给了 TabPFN-4 分组 ID 作为额外输入。[自报]

### 2.2 独立基准的新结论

- **TabArena 仍不覆盖大数据**：v0.1（arXiv 2506.16791 v4，2025-11）只含 500 到 25 万行，明确把 25 万行以上列为未来工作。调参加集成后 RealMLP、TabM、LightGBM 居前。[同行评审]
- **OmniTabBench（华为云＋北大，arXiv 2604.06814）**：3030 个数据集，最多 200 万行。各类最佳模型的胜率 GBDT 31.6%、神经网络 33.9%、TabPFN 34.5%，没有绝对赢家；神经网络在行数多、类别特征多时更常赢，GBDT 在特征偏斜和重尾时更常赢。全部用默认参数。[预印本]
- **离网专项（FMSD @ ICML 2026，Seyedzadeh、Karimi）**：9 个公开离网数据集（1400 到 7.2 万行），TabICLv2 在 8 个上 PR-AUC 胜过 XGBoost，最多高 9 个点。数据都很小。[同行评审，研讨会]

**对你的含义** [推断]：你的数据量（200 万×几百字段）正好落在“没有独立基准”的区间。TabICLv2 开源且能跑百万行，是最便宜的新探针；TabPFN-4 要把数据发到外部 API，运营商数据大概率不允许。

## 三、宽表也能预训练：MaskTab（本版最重要的新证据）

**来源**：浙江大学与网商银行（蚂蚁集团），arXiv 2605.11408，2026-05-12。[预印本]

**设置**：内部信贷数据，64 万有标签、1300 万无标签样本，2500 个特征，平均缺失 49%；有标签部分按时间切分（训练 33 万、验证 18 万、测试 13 万）。和你的场景很像：宽、缺失多、无标签用户远多于有标签用户。

**做法**：

- 可学习的“掩码 token”和“缺失 token”，让模型区分“被遮住”和“本来就没有”。
- 双路训练：掩码重建和监督分类共享同一个 Transformer。
- 重建头用混合专家，不同特征路由到不同专家。
- 沿无标签数据量、特征数、参数量三个方向做缩放实验。
- 把大模型蒸馏成只用 500 个特征的小模型。

**结果**（测试集 AUC／KS）：

| 模型 | 特征数 | AUC | KS |
| --- | --- | --- | --- |
| XGBoost | 500 | 0.7080 | 0.3317 |
| MaskTab-Base（2500 万参数） | 500 | 0.7149 | 0.3398 |
| MaskTab-Distill（2500 万参数） | 500 | 0.7335 | 0.3802 |
| MaskTab-L（1.34 亿参数） | 2000 | 0.7584 | 0.4145 |

在公开的 TabReD 上，MaskTab-Base 在三个分类数据集上都略高于 XGBoost（如 HomeCredit 0.8698 对 0.8670）。

**要注意的地方**：

- 最亮眼的 +0.05 AUC 是 2000 个特征的大模型对 500 个特征的 XGBoost，不完全公平。同为 500 特征时，Base 只高 0.007，蒸馏版高 0.026。蒸馏版的提升说明“大模型看过更多特征和无标签数据后，把知识压进小模型”是有效的。
- 论文没有说 XGBoost 用 2000 个特征时的成绩。
- 消融显示单项收益最大的是“缺失 token”，这一点成本极低，可以立刻用到你的任何深度模型里。

## 四、关系、图和多源数据：电信独有的信号

### 4.1 通话关系图

- **Óskarsdóttir 等（雷克雅未克大学、鲁汶大学、南安普顿大学）**：比利时某运营商 100 万以上预付费用户、6 个月话单，每月一张约 75 万节点、400 万条边的通话图；离网定义为连续 30 天无活动。监督 GraphSAGE 的 AUC 0.794、前 5% 提升度 3.89；只用本地特征的随机森林 0.709、3.80。基线不是 GBDT，所以差距可能被高估。[论文，发表信息未核实]
- **对你的含义** [推断]：离网有社交传染效应，这是宽表里的个人汇总字段很难表达、GBDT 也很难直接利用的信息。你的数据里如果有通话、短信对端关系（哪怕只是脱敏后的边），图分支是最有希望拉开差距的“新信息”。

### 4.2 网络侧数据比换模型更值钱

- **华为诺亚方舟实验室等（SIGMOD 2015）**：国内某大型运营商约 200 万预付费用户、9 个月；BSS 每天约 24GB，OSS 每天约 2.2TB。加入 PS 域（上网）特征 PR-AUC 提升约 14.9%，CS 域（语音）约 12.5%；数据存 4 个月以上收益才饱和；5 天更新一次比 30 天只多 0.7%。最终用随机森林，前 5 万名精度 0.96，原系统 0.68。还做了 A/B 挽留：按挽留分类器匹配优惠后，充值率比随机发优惠再高 10 个百分点左右。[同行评审]
- **诺基亚贝尔实验室（arXiv 2606.04838 v3，2026-11-04）**：某全球大型运营商数千万预付费用户、约 800 个特征、250TB 数据，用 XGBoost。自建的体验质量指数（视频卡顿、首缓冲时长）是第二重要特征；汇总的无线侧计数器信号反而弱。高价值用户更常见的是“降档、少用”这种价值流失，而不是直接离网。[预印本]

### 4.3 关系型数据库模型

- **RelBench 与 KumoRFM-2（Kumo，arXiv 2604.12596，2026-04）**：在多表数据上直接建模。用户离网任务上，KumoRFM-2 的 AUROC 为 69.1（amazon）和 69.3（hm），监督图模型 RelGNN 为 71.0 和 70.9，LightGBM 只有 52.2 和 55.2。但这里的 LightGBM 没有任何特征工程，只用目标表自己的列，不能当作“图模型赢 GBDT”的证据。[预印本]
- **简单基线研究（Würzburg、斯坦福，arXiv 2610.20534）**：在关系图上做固定的低通传播再接 MLP，就能拿到图神经网络大部分效果（v1 平均 73.65 对 75.41）。[预印本] 说明关系信息本身比复杂的图网络结构更重要。
- **蚂蚁国际 Antom 3-in-1（arXiv 2611.25403，2026-11）**：约 69 亿参数、每任务激活约 17 亿，序列、表格、图三路输入联合，序列用“前缀与未来对比”预训练。线上 30% 流量对周期重训的 XGBoost：拒付率降 37.7%，平均延迟 46.7 毫秒（A10）；只用 25% 标签的预训练模型胜过全量标签从头训练的模型。[自报] 这是目前看到的“三路融合端到端模型线上大幅胜过 GBDT”的最强工业案例，但架构细节未公开，无法复现。

## 五、行为序列：补充的证据

| 研究 | 时间 | 关键事实 | 对你的启示 | 可信度 |
| --- | --- | --- | --- | --- |
| PRAGMA 原论文（Revolut＋NVIDIA，arXiv 2604.08649 v2） | 2026-08-24 | 1000 万、1 亿、10 亿参数三档；2600 万用户、240 亿事件、2070 亿 token；遮盖 15% token、10% 事件、10% 字段类；只报相对提升，营销沟通 PR-AUC +79.4%、ROC-AUC +20.4%（LoRA 列）；论文正文没说明基线是什么 | 第二版引用的 +163.7% 是 AUUC 口径，这次从原文读到的是另一张表的 PR-AUC，两者不矛盾，但都无法和 GBDT 直接比 | [预印本，自报] |
| LLM4ES（Sber，CIKM 2025） | 2025-12 v2 | 把事件序列转成文本，微调 Llama-3.2-3B 取嵌入；Rosbank 离网 AUC 0.851，CoLES 0.841，聚合特征＋LightGBM 0.827 | 大模型做用户嵌入有效，但比 CoLES 只高 0.01，成本高得多 | [同行评审] |
| EBES（事件序列基准，arXiv 2410.03399） | 2024–2025 | 10 个数据集；前三名都是 GRU 类（CoLES、GRU、MLEM）；聚合统计＋MLP 在多数真实数据集上离最好模型不到 5%；打乱事件顺序对多数真实数据集影响很小 | 序列模型的收益主要来自“更细的原始信息”，不一定来自顺序本身；GRU 是强基线 | [预印本] |
| INTENT（KTH、Unbox AI，arXiv 2611.13069） | 2026 | 跨时间切分后 SASRec 掉 25%–68% 的效果，新用户只差 4% | 再次说明必须用时间外测试 | [预印本] |
| AmEx 违约预测竞赛（Kaggle 2022） | 2022 | 每个客户 13 个月×约 190 个特征，形状和你的 16 周宽表最像；第 2 名只用 LightGBM；第 15 名用 LightGBM 软标签蒸馏 Transformer 再 50：50 混合；NVIDIA 用自回归 RNN 预测未来月份再喂给 XGBoost，指标 +0.003 | 在“按期汇总的宽表序列”上，纯序列网络很难单独胜出，最好的用法是蒸馏和混合 | 竞赛总结，[二手] |
| BehaveGPT（清华＋荣耀） | 2025 | 设备侧 App 使用日志预训练，40 万到 2400 万参数、最多 6 亿条记录，拟合出缩放律，最优数据与参数比约 5 | 用户行为模型的缩放律和语言模型不同，不必盲目做大 | [预印本] |

## 六、挽留决策：增益建模的反面证据和新方法

- **Orange Belgium 公开挽留数据（ULB 与 Orange Belgium，arXiv 2312.07206）**：2020 年 9–12 月三次真实挽留活动，高风险用户里随机留对照组，11,896 人、178 个特征，两个月离网率约 3.4%（触达）对 3.6%（对照）。普通响应模型的 AUUC 约 0.26，T-learner 约 0.25，增益随机森林约 0.19，但不确定性很大（±0.47）。作者说合作方实践中也观察到同样现象。[预印本] 这是目前唯一公开的真实运营商离网增益数据，可以直接拿来练手。
- **DUMOM（腾讯金融科技等，arXiv 2406.00335）**：在 Criteo 和 Lazada 上重测 13 个深度增益模型（DragonNet、EUEN、DESCN 等），新模型比 S／T-learner 好得不多，没有一个稳定领先，对去重和归一化很敏感，训练和测试分布不同时泛化差。[预印本]
- **DFCL（美团、南京大学，KDD 2024）**：把增益模型和预算分配一起训练，损失 = 预测损失＋决策损失（用拉格朗日对偶处理预算约束），已在美团多个营销场景上线。[同行评审] 这就是“决策模型思想”在营销里最直接的落地方式：直接优化分配结果，而不是先估增益再分配。
- **稳定性研究（Applied Sciences 2026 年 5 月）**：在 IBM Telco 半合成数据上，四象限模型增量收入最高，但目标人群的重合度只有约 0.54，换个随机种子名单变化很大；用合同类型当代理处理变量时，所有增益模型都是负收益。[同行评审]

**对你的含义** [推断]：P3 方向不变，但预期要放低。前提是有随机不触达组；验收除了 Qini／AUUC，还要看名单在不同种子和不同月份之间的稳定性；如果数据量够，可以试 DFCL 式端到端分配。

## 七、混合方法和评估陷阱

- **NSR-Boost（Qfin、天津大学，2026）**：冻结线上 GBDT，用浅树找到它出错多的区域，再让大模型为每个区域生成可解释的“专家规则”，最后用小 XGBoost 汇总。线上三个客群 AUC +0.37% 到 +1.17%。[论文，自报，会议信息未核实] 提供了一种“不替换 GBDT、但让它更好”的思路，适合作为对照组。
- **LLM-Boost／PFN-Boost（马里兰大学等，arXiv 2502.02672）**：用大模型或 TabPFN 的预测当 XGBoost 的初始分数。小样本时有用，样本到几百以上就与 XGBoost 持平。[预印本] 对你的 200 万样本意义不大。
- **IBM Telco 基准审计（arXiv 2610.00118，2026-09）**：先过采样再切分会让离网类 F1 虚高约 13 个点；按 50 美元挽留成本和 24 个月价值算，成本最优阈值比 F1 最优阈值低 5 到 10 倍；双峰概率分布下温度缩放失效，等渗回归更稳。[预印本] 这些检查应加进你的 P0。

## 八、开源实现和公开数据集

### 8.1 开源库（2026-12-12 用 git 确认仓库存在）

| 库 | 用途 |
| --- | --- |
| [yandex-research/tabm](https://github.com/yandex-research/tabm) | TabM 参数高效集成，P0 首选深度基线 |
| [yandex-research/tabred](https://github.com/yandex-research/tabred) | TabReD 工业宽表基准和时间切分协议 |
| [pyg-team/pytorch-frame](https://github.com/pyg-team/pytorch-frame) | 表格深度学习统一框架（FT-Transformer、ExcelFormer 等），和 PyG 图模型可以拼 |
| [snap-stanford/relbench](https://github.com/snap-stanford/relbench) | 关系型数据库基准，含用户离网任务和时间安全的切分 |
| [dllllb/pytorch-lifestream](https://github.com/dllllb/pytorch-lifestream) | CoLES 等事件序列自监督方法 |
| [soda-inria/tabicl](https://github.com/soda-inria/tabicl) | TabICLv2，开源表格基础模型，可跑百万行 |
| [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN) | TabPFN 客户端和权重（注意非商用许可） |
| [autogluon/tabarena](https://github.com/autogluon/tabarena) | TabArena 基准，可复现对比 |
| [uber/causalml](https://github.com/uber/causalml) | 增益建模，含元学习器和增益树 |
| [py-why/EconML](https://github.com/py-why/EconML) | 异质处理效应估计，含 DR、DML |
| [maks-sh/scikit-uplift](https://github.com/maks-sh/scikit-uplift) | 增益模型评估（Qini、AUUC）和公开数据加载 |
| [meta-recsys/generative-recommenders](https://github.com/meta-recsys/generative-recommenders) | Meta HSTU 生成式序列模型，可借鉴长序列用户建模 |

MaskTab、Antom、PRAGMA、nuFormer 都没有开源代码。

### 8.2 公开数据集

| 数据集 | 规模和形状 | 适合做什么 |
| --- | --- | --- |
| Orange Belgium 挽留增益数据 | 11,896 人、178 特征、真实随机对照 | 唯一的真实运营商挽留增益数据，练 P3 |
| AmEx 违约预测（Kaggle） | 约 46 万训练客户、13 个月×约 190 特征 | 和你的“16 周宽表”形状最接近，练 P1 序列化和蒸馏 |
| RelBench（rel-amazon、rel-hm 等） | 多表、百万级，含用户离网 | 练关系／图分支和时间安全切分 |
| KKBox 离网（WSDM Cup 2018） | 订阅＋每日收听日志 | 订阅制离网＋行为序列 |
| Yambda、VK-LSVD | 百万到千万用户、数十亿事件 | 已在实施方案里用作序列预训练演练 |
| IBM Telco、Iranian Churn、Cell2Cell、Orange KDD Cup 2009 | 几千到几万行 | 只适合调试管线；IBM Telco 已被指出有泄露陷阱 |
| Criteo Uplift | 约 1400 万样本、12 特征 | 增益模型的规模测试 |

KKBox、Cell2Cell、KDD Cup 2009 的规模和 AmEx 的训练客户数是我根据已知资料写的，这次没有重新打开数据页核对。

## 九、对 P0–P4 实验方案的修订

| 编号 | 原方案 | 本版修订 | 依据 |
| --- | --- | --- | --- |
| P0 | 时间切分下比 GBDT、TabM、MLP-PLR | 加三项：在 GBDT 上先试加入 OSS／体验质量字段，看“信息上限”还能抬多少；加泄露审计（先切分再采样、单字段 AUC 过高即查）；阈值按成本最优而不是 F1 最优 | SIGMOD15、诺基亚、Telco 审计 |
| P1 | 16 周当序列 | 不变；序列编码器先用 GRU 做强基线，再试 Transformer | EBES、CoLES |
| **P1.5（新增）** | 无 | **在全部在网用户的宽表上做掩码预训练**：缺失 token＋掩码 token，掩码重建与离网分类共享主干；比较 500 字段和全部字段、两种无标签数据量；最后蒸馏回小模型。成本远低于 P2，且不需要原始事件数据 | MaskTab |
| P2 | 序列自监督预训练＋宽表联合融合 | 加第三路：**通话关系图分支**（先用固定低通传播或 GraphSAGE 生成用户图嵌入，离线算好再查表），形成序列＋宽表＋图的三路融合 | Óskarsdóttir、Antom、简单基线研究 |
| P3 | 增益与利润 | 先用 Orange Belgium 公开数据跑通流程；验收加名单稳定性；有条件时试 DFCL 式端到端预算分配；只在头部名单上做校准 | Orange Belgium、DUMOM、DFCL、StartLux 按策略校准 |
| P4 | 蒸馏上线 | 不变；TabICLv2 可作本地教师或探针，TabPFN-4 因只有外部 API，运营商数据大概率不能用 | TabICLv2、TabPFN-4 |
| 文本 | 无 | 客服、投诉文本用决策模型或微调小编码器打标签再作为特征；先用几百条标注比较两者 | Rafe & Das、TypedBench |

**按投入产出排序的建议** [推断]：P0（含新数据源）→ P1.5 宽表预训练 → P1 序列 → P2 三路融合 → P3 → P4。P1.5 提前，是因为它直接用你现有的宽表，最可能最先看到“端到端稳定超过 GBDT”的信号。

## 十、查到了什么、没查到什么

- **没查到**：三大运营商（九天、星辰、元景）关于用户行为基础模型或离网预测的技术论文和量化结果；国内电信行业的公开离网数据集（只查到教学用的小数据和博客）；任何在 100 万行以上电信宽表上、独立复现的“深度模型胜过调好 GBDT”的结果。
- **只有自报**：Antom 线上结果、PRAGMA、TabPFN-4、LimiX-2、Liquid d1.2、Perplexity Decider v1.3、BT 的 Pega 案例。
- **二手转述**：Intern-Decision（量子位转述，图表数据未读到）、Strands Decider v2、Microsoft-Decision-1.1、Celeris。
- **数字口径问题**：MaskTab 标题里的“+5.04% AUC”实际是绝对差值；PRAGMA 没公开基线是什么；RelBench 里的 LightGBM 没做特征工程。
- **第一版、第二版需要更正的地方**：没有发现与新来源矛盾的结论。第一版中“微软 1.1 约 68 分”现有二手来源为 67.8；第二版中 TabPFN-3.5 的规格（100 万行、2 万特征）已由官方文档确认，并补充了权重非商用这一限制。

## 来源

**决策模型**

- [Jev Alternatives: 9 AI Decision Models Compared（Rezolve.ai，2026）](https://www.rezolve.ai/blog/jev-alternatives)
- [d1.2: State-of-the-Art Omnimodal Decision Models（Liquid AI，2026-11-16）](https://liquid.ai/blog/d1-2)
- [Perplexity Decider v1.3（MarkTechPost，2026-11-13）](https://www.marktechpost.com/2026/11/13/perplexity-decider-v1-3-open-weight-decision-models-locate/)
- [AWS Strands Decider v2（The New Stack，2026-11-23）](https://thenewstack.io/aws-strands-decider-v2/)
- [AWS debuts Strands Decider 2B（SiliconANGLE，2026-10-01）](https://siliconangle.com/2026/10/01/aws-debuts-strands-decider-2b-a-first-lightweight-decision-model-for-accelerate-agentic-workflows/)
- [Model Studio Releases Its Official Decision Model（阿里云博客，2026-12-03）](https://www.alibabacloud.com/blog/model-studio-releases-its-official-decision-model-and-hiroute-beats-openai-decisions-in-testing_603845)
- [阿里云百炼 decision model API 文档](https://help.aliyun.com/zh/model-studio/decision-model-api)
- [比 Jev 快 2-3 倍的国产开源模型来了：Intern-Decision（AITNT 转载量子位，2026-09-29）](https://m.aitntnews.com/newDetail.html?newId=29838)
- [StartLux-Decision（arXiv 2610.17309）](https://arxiv.org/pdf/2610.17309)
- [Karpo decision 4B（Hugging Face）](https://huggingface.co/MachinePulseAI/karpo-decision-4B)
- [Benchmarking System One decision models against trained classifiers and language models（Rafe、Das，arXiv 2610.00346）](https://arxiv.org/pdf/2610.00346)
- [TypedBench（Sharma 等，arXiv 2610.11392）](https://arxiv.org/pdf/2610.11392)

**决策智能平台与电信方案**

- [PegaWorld 2026: BT Business and Pega Customer Decision Hub（Pega，2026-06-11）](https://www.pega.com/insights/resources/pegaworld-2026-bt-business-elevating-customer-engagement-ai-and-pega-customer)
- [IDC MarketScape: Worldwide Decision Intelligence Platforms 2026（SAS 提供的摘录）](https://www.sas.com/content/dam/sasdam/documents/2026-09/idc-marketscape-worldwide-decision-intelligence-platforms-2026-vendor-assessment.pdf)
- [中科闻歌 Decitron 决策机（凤凰网财经，2026-06）](https://finance.ifeng.com/c/8tkFVBrjvt5)
- [运营商实践 AI 赋能垂直行业标杆案例集 2026（GSMA 大中华区，2026-11）](https://www.gsma.com/about-us/regions/greater-china/wp-content/uploads/2026/11/CN-运营商实践AI赋能垂直行业标杆案例集-2026.pdf)
- [GraphSAGE 电信离网预测（Óskarsdóttir 等，南安普顿大学存档）](https://eprints.soton.ac.uk/437099/1/graphSageChurn.pdf)
- [Telco Churn Prediction with Big Data（Huang 等，SIGMOD 2015）](https://users.wpi.edu/~yli15/Includes/SIGMOD15-huang.pdf)
- [From Network Experience to Subscriber Retention（诺基亚贝尔实验室，arXiv 2606.04838）](https://arxiv.org/html/2606.04838)

**表格基础模型与基准**

- [Prior Labs 模型文档（版本、规模、许可）](https://docs.priorlabs.ai/models)
- [Prior Labs Releases TabPFN-4（MarkTechPost，2026-12-02）](https://www.marktechpost.com/2026/12/02/prior-labs-tabpfn-4-tabular-foundation-model-10-million-rows/)
- [TabICLv2（Qu 等，arXiv 2602.11139）](https://arxiv.org/pdf/2602.11139)
- [LimiX-2（Hugging Face）](https://huggingface.co/stableai-org/LimiX-2)
- [TabArena v4（arXiv 2506.16791）](https://arxiv.org/html/2506.16791v4)
- [OmniTabBench（arXiv 2604.06814）](https://arxiv.org/html/2604.06814)
- [Benchmarking Tabular Foundation Models for Churn Prediction（FMSD @ ICML 2026）](https://lacuna.tiptreesystems.com/work/benchmarking-tabular-foundation-models-for-churn-prediction/wrk_9685d5c23280d16ef28d837e5bff5815)
- [MaskTab（Zheng 等，arXiv 2605.11408）](https://arxiv.org/pdf/2605.11408)

**关系与图**

- [KumoRFM-2（arXiv 2604.12596）](https://arxiv.org/html/2604.12596)
- [RelBench v2（arXiv 2602.12606）](https://arxiv.org/abs/2602.12606)
- [Revisiting Simple Baselines for Relational Deep Learning（arXiv 2610.20534）](https://arxiv.org/pdf/2610.20534)
- [Antom 3-in-1 Transformer: A Payment Foundation Model（arXiv 2611.25403）](https://arxiv.org/pdf/2611.25403v1)

**行为序列**

- [PRAGMA: Revolut Foundation Model（arXiv 2604.08649）](https://arxiv.org/html/2604.08649)
- [LLM4ES（Shestov 等，arXiv 2508.05688）](https://arxiv.org/html/2508.05688v2)
- [EBES: Easy Benchmarking for Event Sequences（arXiv 2410.03399）](https://arxiv.org/pdf/2410.03399)
- [INTENT（arXiv 2611.13069）](https://arxiv.org/pdf/2611.13069)
- [BehaveGPT（arXiv 2505.17631）](https://arxiv.org/html/2505.17631v1)
- [AMEX Default Prediction 竞赛总结](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)
- [Predicting Credit Defaults Using Time-Series Models with RNNs and XGBoost（NVIDIA 技术博客）](https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/)
- [Early Churn Prediction from Large Scale User-Product Interaction Time Series（Dream11，arXiv 2309.14390）](https://arxiv.org/pdf/2309.14390)

**增益、决策与评估**

- [A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling（Orange Belgium，arXiv 2312.07206）](https://arxiv.org/html/2312.07206v1)
- [Benchmarking for Deep Uplift Modeling in Online Marketing（arXiv 2406.00335）](https://arxiv.org/html/2406.00335v1)
- [Decision Focused Causal Learning for Direct Counterfactual Marketing Optimization（美团，KDD 2024）](https://arxiv.org/html/2407.13664v1)
- [稳定性导向的挽留策略选择（Pacella 等，Applied Sciences 2026, 16, 4918）](https://airus.unisalento.it/retrieve/3a279f6b-305b-4078-adb3-00e8c5b8b0ef/applsci-16-04918-with-cover.pdf)
- [NSR-Boost（arXiv 2601.10457）](https://arxiv.org/html/2601.10457v2)
- [Transformers Boost the Performance of Decision Trees（arXiv 2502.02672）](https://arxiv.org/html/2502.02672v2)
- [The Hidden Costs of 99% Accuracy: A Trustworthiness Audit of the Telco Customer Churn Benchmark（arXiv 2610.00118）](https://arxiv.org/pdf/2610.00118)
