# 决策模型调研：Jev、GPT-6 Luna Decisions、aiXdecision 及同类产品

截至 2026-12-11

## 摘要

“决策模型”是 2026 年 9 月后迅速成形的一个新品类：模型不生成文字，而是读入一段材料（文本、JSON、图片等）和一组预先写好的问题，对每个选项直接给出概率。它定位在规则引擎和大语言模型之间，用来做分类、路由、审核、打分和智能体下一步动作的选择，单次调用通常在 0.1–0.3 秒、费用为每百万输入 token 几美分，输出不收费。

- **Jev（TypeSafe AI）**：2026-09-15 发布，开创并命名了这个品类（“System One 模型”）。当前版本 Jev 1.14（2026-10-14），每百万输入 token 0.042 美元，速度在主流 API 中最快（约 92 毫秒/任务）。闭源，有第三方分析认为它基于阿里 Qwen 微调，TypeSafe 未回应。
- **GPT-6 Luna Decisions（OpenAI）**：你写的“GTP-6”应为 GPT-6。它不是单独的模型，而是 OpenAI 的 Decisions API 以 GPT-6 Luna 为底座提供的决策能力；9 月底 DevDay 预告，2026-10-22 全面开放。每百万输入 token 0.10 美元，上下文约 110 万 token，生态最成熟，但在 Artificial Analysis 的决策榜单上只排 28 个模型中的第 26 名（60 分）。
- **aiXdecision（硅心科技 aiXcoder）**：北大系代码模型公司今天（2026-12-11）宣传开源的 4B 软件工程决策模型，Apache-2.0，基于 Qwen3.5-4B，可单卡私有部署，并附 6 个可接入 Claude Code 的技能。它在自建的软件工程决策评测上以 92.5% 领先 Jev 1.14（91.6%）和 Luna Decisions（89.38%），但所有成绩均为厂商自报，在通用的 Decision Index 0.4.1 上并非第一。
- **其他值得关注**：Google Gemini Decision 1（唯一直接吃音频、视频、PDF 的大厂产品）、微软 Microsoft-Decision-1/1.1、Cloudflare 开源的 Clef/Clef-flash、Fastino GLiDE、Nace AI Drex Max（目前 Artificial Analysis v2 榜首之一）、Perplexity Decider、阿里 Qwen-Audio-Jev 等。
- **对产品经理的结论**：这类模型适合“高频、问题固定、选项有限、需要置信度”的环节，能把这部分调用的成本和延迟降一到两个数量级；但各家评测口径混乱、大部分成绩是自报，选型前一定要用自己的标注数据测准确率和校准度，并用统一接口层避免被单一供应商锁定。

本报告按“已有第三方数据 / 厂商自报 / 媒体或第三方推测”区分可信度。我没有调用任何一家的 API 亲自测试，所有数字均来自下文列出的来源，访问日期为 2026 年 12 月。

## 一、什么是决策模型

决策模型（decision model，也叫 small judgment model）是一类判别式模型：你提供“状态”（state）和若干类型化问题，模型对每个问题一次性返回概率分布，而不是生成一段文字让你再去解析。

**三种通用题型**（各家名字略有不同）：

| 题型 | 含义 | 返回 |
| --- | --- | --- |
| 是非（Jev/OpenAI 叫 `noul`，aiXdecision 叫 `predicate`） | 某个条件是否成立 | “是”的概率 |
| 选择（`choice`） | 从给定选项里挑 | 每个选项的概率 + 最可能的选项 |
| 打分（`score`） | 按给定等级量表打分 | 每个等级的概率 + 期望分 |

**和现有方案的区别**：

- 比起让聊天大模型输出 JSON：快 10–40 倍、便宜一到两个数量级，而且直接给出概率，不用靠 token 概率估置信度。
- 比起自己训练分类器：零样本可用，类别在调用时临时定义，标签变了不用重训。
- 比起规则引擎：能处理非结构化输入。

**时间线**：

- 2026-09-15：TypeSafe AI 发布 Jev，品类诞生。
- 2026-09 下旬：OpenAI 在 DevDay 预告 Decisions API。
- 2026-10-01：Cloudflare 开源 Clef。
- 2026-10 月中：微软 Microsoft-Decision-1、Fastino GLiDE v1.2、Databricks、Snowflake 等跟进。
- 2026-10-13：Artificial Analysis 发布 Decision Index v1；11-08 发布 v2。
- 2026-11-11：Google 发布 Gemini Decisions API。
- 2026-11 下旬至 12 月：Nace AI Drex Max、阿里 Qwen-Audio-Jev、aiXcoder aiXdecision 等垂直或开源模型出现。

## 二、你点名的三个模型

### 1. Jev（TypeSafe AI）

**一句话**：开创决策模型品类的闭源 API，便宜、最快，但底层模型来路有争议。

| 项目 | 内容 |
| --- | --- |
| 开发方 | TypeSafe AI（旧金山，2024 年成立）。CEO Diogo Almeida 曾在 OpenAI 工作约四年，联合创始人 Erik Gafni、Sasha Sheng |
| 融资 | 发布当天宣布 4000 万美元种子轮，DCVC 领投（Forbes 报道估值约 2 亿美元） |
| 发布 | 2026-09-15 有限早期访问；Jev 1.13（2026-09-17）；Jev 1.14（2026-10-14） |
| 名字 | 取自经济学家 Jevons 和“杰文斯悖论”，TypeSafe 称之为第一款“System One 模型”（快速直觉判断） |
| 能力 | 文本为主；1.14 扩展了实验性图片输入，并新增 `box` 题型（在图中定位物体）；所有问题并行回答，互相不能依赖 |
| 上下文 | Jev 1.14 为 262,144 token（早期版本资料写 32k–64k） |
| 价格 | 每百万输入 token 0.042 美元，输出免费；批量把多个问题放进一次调用可省约 12 倍 |
| 使用方式 | 官方 API、OpenRouter、Vercel AI Gateway 等；截至 10 月新用户注册暂停，速率上限 80 次/秒 |
| 训练 | 只用合成数据，用自称的 RLCD（校准决策强化学习）训练；未公开架构、权重和技术报告 |

**评测**：

- Artificial Analysis Decision Index v1（2026-10）：Jev 1.13 得 58 分，0.13 秒/任务，每百万任务 42 美元。
- Artificial Analysis v2.1（2026-11-17 快照，转引自 Towards AI）：Jev 1.14 得 66 分，92 毫秒/任务，每百万任务约 156 美元，速度在四家主流 API 中最快。
- TypeSafe 自称比前沿大模型快 40–200 倍、便宜 40–400 倍，但它自己也承认这些工作流是内部团队搭的，可能有偏差。

**争议与局限**：

- 2026-11-26 研究公司 Modaic 发布分析，认为 Jev 很可能是阿里 Qwen3.5-35B-A3B（混合专家，激活约 30 亿参数）的微调版，依据是自我身份测试、分词器与响应时间对比、吞吐曲线。这是第三方推测，TypeSafe 未公开回应。
- 闭源、注册暂停、不能私有部署，对数据合规要求高的企业是硬伤。
- 不能生成文字，问题之间有依赖时要分多次调用。

### 2. GPT-6 Luna Decisions（OpenAI）

**一句话**：OpenAI 用最小的 GPT-6 Luna 做底座、通过专门的 Decisions API 提供的决策能力，生态和企业配套最全，但在第三方榜单上分数偏低。

| 项目 | 内容 |
| --- | --- |
| 开发方 | OpenAI |
| 名称说明 | 你写的“GTP-6”应为 GPT-6。“Luna Decisions”是 OpenRouter 等平台给 Decisions API 上的 gpt-6-luna 起的名字，OpenAI 官方叫 Decisions API，目前只支持 gpt-6-luna 一个模型 |
| 发布 | GPT-6 Luna 与 GPT-6 Sol 于 2026-09-22 发布；Decisions API 在 9 月底 DevDay 上以有限预览发布，10 月初公测，2026-10-22 全面开放 |
| 能力 | 输入文本、JSON、带工具调用的消息数组、图片；不支持文件和音频。每次请求 1–400 个问题（公测期为 200 个）；打分题支持 2–10 级量表 |
| 上下文 | OpenRouter 标注约 110 万 token |
| 价格 | 每百万输入 token 0.10 美元，缓存输入 0.01 美元（OpenRouter 显示缓存读取免费），输出免费；欧盟区经 Azure 为 0.12 美元 |
| 配套 | 美国/欧盟数据驻留、Private Link、Decisions Playground、与语音产品 GPT-Live 打通、提示缓存 |
| 使用方式 | OpenAI 官方 API、Azure、OpenRouter。注意它不是聊天补全接口，常规 SDK 的 chat 调用不能直接用 |

**评测**：

- Artificial Analysis 决策榜单（v2.1）：60 分，28 个模型中第 26 名，低于中位数 67；每百万任务 339 美元（第 23 名），206 毫秒/任务。
- aiXdecision 公布的对比表中，它在 Decision Index 0.4.1 上只有 47.43 分（aiXcoder 自测）。
- 客户案例（厂商和客户自报，未独立核实）：Datadog 称 p95 延迟比前沿模型快 40 倍；Sierra 称 p95 低于 280 毫秒、每次调用便宜 90%；Speak 称下一步动作耗时从 1.4 秒降到 0.13 秒。
- OpenRouter 上的主要使用者是内容平台和审核类应用（Fliki、Kadoa 等）。

**局限**：分数在榜单中靠后；按 token 计价看似便宜，但因为长材料要逐题计费，换算成“每百万任务”成本反而比 Jev、微软高一倍多；只能用 OpenAI 托管，不能私有部署。

### 3. aiXdecision（硅心科技 aiXcoder）

**一句话**：国内首个开源、专攻软件工程场景的 4B 决策模型，可以本地部署，但成绩全是自报，且是今天刚发布。

| 项目 | 内容 |
| --- | --- |
| 开发方 | 硅心科技（aiXcoder），孵化自北京大学软件工程研究所，此前做 aiXcoder-7B 代码模型和 aiXcompact-4B 上下文压缩模型 |
| 发布 | 媒体稿（机器之心供稿、网易转载）日期 2026-12-11；Hugging Face 权重名为 aiXdecision-261115，评测日期为 2026 年 11 月 |
| 规模与底座 | 约 4B 参数，基于 Qwen3.5-4B 微调（Hugging Face 元数据写 5B，页面未解释） |
| 许可 | Apache-2.0，开放权重、推理代码和技术报告 |
| 能力 | 文本决策；三种题型（predicate、choice、score）；覆盖 20 类软件工程判断，如工具选择、上下文取舍、测试断言检查、错误处理规则、模型路由 |
| 训练 | 监督微调 + 决策分布蒸馏，训练数据参考近 200 个开源项目 |
| 部署 | 需用其 GitHub 仓库里的 PyTorch 或 vLLM 后端（不能用普通的 transformers 生成接口）；参考配置为单张 A100 40GB、BF16；默认上下文 65,536 token，每次 1–400 个问题 |
| 配套 | 6 个可直接接入 Claude Code 的技能：完成验证、测试断言检查、代码导航、输出保留、只读工具选择、代码行为判断；官方称 6 个都通过了 A/B 测试 |

**评测（全部为 aiXcoder 自测）**：

| 评测 | aiXdecision-4B | Jev 1.14 | GPT-6 Luna Decisions |
| --- | --- | --- | --- |
| SWE Decision Bench（4000 题，软件工程） | **92.50%** | 91.60% | 89.38% |
| DecisionBench 公开版（通用） | **81.32%** | 73.79% | 74.49% |
| Decision Index 0.4.1 公开版 | 67.53 | 60.62 | 47.43 |
| JevBench 公开核心（231 题） | 88.74% | 88.31% | **90.48%** |

校准指标：NLL 0.2181、Brier 0.1173、ECE 2.03%（Jev 1.14 为 7.53%）。

**需要留意**：

- SWE Decision Bench 的数据托管在 aiXcoder 自己的 Hugging Face 账号下，看起来是它自建的评测，主场优势明显。
- 宣传稿标题说“超越 Jev 1.14、GPT-6 Luna Decisions”，但在通用的 Decision Index 0.4.1 上，它的 67.53 分略低于同为 4B 的 Karpo Decision 4B（67.58）和 StartLux v1.1 4B Instant（67.83）；JevBench 上也输给了 Luna Decisions。
- 尚未出现在 Artificial Analysis 的榜单上，也没有云服务商托管。
- 官方自己说明：复杂推理、规划和代码生成仍要靠通用大模型，它只负责高频的结构化判断。

## 三、其他值得关注的决策模型

| 模型 | 开发方 | 发布 | 形态 | 要点 |
| --- | --- | --- | --- | --- |
| Gemini Decision 1 | Google | 2026-11-11 | 闭源 API | 唯一直接支持音频、视频、PDF 的大厂产品；每次最多 1000 个问题；每百万输入 0.10 美元，AI Studio 有免费额度；AA v2.1 得 66 分，211 毫秒 |
| Microsoft-Decision-1 / 1.1 | 微软 | 2026-10-12（1.0） | 闭源 API（Microsoft Foundry、OpenRouter） | 1.0 基于 Qwen3.5-9B，微软称将改用自家和 OpenAI 模型；每百万输入 0.042 美元；只支持文本和 JSON；1.0 在 AA v2.1 得 62 分，1.1 据报道得 68 分 |
| Clef / Clef-flash | Cloudflare | 2026-10-01 | 开放权重（Apache-2.0）+ Workers AI 托管 | 分别冻结 Qwen3.8-27B、Qwen3.5-9B 加 LoRA；Clef 支持图片；Clef-flash 中位延迟 38.8 毫秒；附带 RL 微调服务；每百万输入 0.24 / 0.09 美元 |
| GLiDE v1.2 | Fastino Labs | 2026-10-22 | 权重公开但“仅限内部使用”，另有 API | 自称首个“会思考的决策模型”，约 26B 参数；AA v2 得 73 分（并列第一梯队），准确率单项最高；但对长文档按每题重复计费，每百万任务 780 美元 |
| Drex Max v1.1 | Nace AI | 2026-11 | 开放权重（Open RAIL-M，有商用限制） | 27B，支持文本、图片、JSON、视频，上下文 26.2 万 token；AA v2 得 73 分并列榜首，每百万任务 102 美元，275 毫秒；有面向金融的 Drex for Finance |
| Mammoth 27B / Elephant 9B | Baseten | 2026 秋 | — | Mammoth 在 AA v2 得 72 分，一致性测试 96 分；Elephant 9B 70 毫秒 |
| Decider / Decider Flash | Perplexity | 2026 秋 | API | 主打带来源引用；Decider v1.2 在 AA v2 上处于成本最优前沿（每百万任务 68 美元） |
| Celeris-1.1 Decision | Celeris | 2026 秋 | API | 最便宜（每百万任务 14 美元）、最快（56 毫秒），原始准确率低但校准好 |
| d1 系列 | Liquid AI | 2026 秋 | — | 支持图片、音频、视频 |
| Mercury Decide | Inception | 2026 秋 | API | 扩散模型公司出品，资料有限 |
| Qwen-Audio-Jev | 阿里千问音频团队 | 2026-11-30 | 开源 | 决策型音频模型，做声纹、合成语音检测、轮次结束判断等；Base 版基于 Qwen3.5-35B-A3B，Tiny 版基于 0.8B 可上端侧。资料来自推广稿，未见原始技术报告 |
| ai_decide / Snowflake Decision | Databricks / Snowflake | 2026-10 | 数据平台内置 SQL 函数 | 在数仓里直接对表做判断 |
| Strands Decider | AWS | 2026 秋 | 开放权重 | 可经 Ollama、vLLM、Hugging Face 自托管 |
| xDecision | 社区（Hugging Face 用户 mccoysc） | 2026 | 开源（Apache-2.0） | 约 3.22 亿参数、基于 mmBERT 的多语言小模型，适合极低成本场景，作者提示高风险场景须人工复核 |

“2026 秋”表示我只确认到它在 2026 年 9–11 月的榜单或报道中出现，没找到确切发布日期。

## 四、评测口径要先看清

这个品类的分数非常容易被误读，因为至少有四套口径同时在用：

1. **Artificial Analysis Decision Index**（第三方，最有参考价值）：v1（2026-10-13）用知识、推理、工具调用、安全分类四项；v2（2026-11-08）改用“决策分”，同时奖励答对和置信度校准，45% 题目为私有，并加入 1500 份文档的 AA-Paperclip 提取测试；现在是 v2.1。同一模型在 v1 和 v2 的分数不能直接比。
2. **Decision Index 0.x**（如 0.2.1、0.4、0.4.1）：厂商宣传里常引用，看起来是另一套社区/厂商评测，与 Artificial Analysis 不是一回事。aiXdecision、Fastino、Nace AI 的“SOTA”说法多基于这一套，且多为自测。
3. **JevBench、EvalSafe-O*NET**：TypeSafe 推出的评测，后者已被 Artificial Analysis v2 纳入。
4. **厂商自建评测**：如 aiXcoder 的 SWE Decision Bench，只能说明在该场景内的表现。

**v2 版的几个关键发现**（Artificial Analysis）：

- 最好的决策模型（约 73 分）比最好的语言模型（Claude Haiku 5.5 最高档 77 分、GPT-6 Luna 最高档 76 分）只低约 3 分，但成本低 15–60 倍、速度快约 40 倍。
- 决策模型之间“每百万任务成本”相差 60 倍以上，计费方式（长材料是否按每个问题重复计费）和 token 单价一样重要。
- 校准会改变排名：准确率不高但置信度诚实的模型，在决策分上可以追平准确率更高的模型。

## 五、对比总表

| | Jev 1.14 | GPT-6 Luna Decisions | aiXdecision-4B | Gemini Decision 1 | Microsoft-Decision-1 | Clef | Drex Max v1.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 开发方 | TypeSafe AI | OpenAI | 硅心科技 | Google | 微软 | Cloudflare | Nace AI |
| 发布 | 2026-10-14（品类始于 09-15） | 2026-10-22 全面开放 | 2026-12-11 宣传 | 2026-11-11 | 2026-10-12 | 2026-10-01 | 2026-11 |
| 开源 | 否 | 否 | 是，Apache-2.0 | 否 | 否 | 是，Apache-2.0 | 是，有商用限制 |
| 私有部署 | 不能 | 不能 | 能（单卡 A100） | 不能 | 不能 | 能 | 能 |
| 输入 | 文本，图片实验中 | 文本、JSON、图片 | 文本 | 文本、图片、音频、视频、PDF | 文本、JSON | 文本、图片 | 文本、图片、JSON、视频 |
| 每百万输入 token | 0.042 美元 | 0.10 美元 | 自建算力 | 0.10 美元 | 0.042 美元 | 0.24 美元（托管） | 未公布 |
| AA 决策榜（v2.x） | 66 | 60 | 未上榜 | 66 | 62（1.1 约 68） | 有上榜，分数未查到 | 73 |
| 每百万任务成本（AA） | 约 156 美元 | 339 美元 | — | 约 345 美元 | 约 143 美元 | 859 美元 | 102 美元 |
| 延迟/任务 | 92 毫秒 | 206 毫秒 | 未公布 | 211 毫秒 | 274 毫秒 | 209 毫秒（中位） | 275 毫秒 |
| 最适合 | 通用文本判断，追求最快最便宜 | 已在 OpenAI 生态、要合规配套 | 研发智能体、CI/CD、代码数据不出域 | 多模态材料 | 微软 Azure 生态 | 想自托管或要微调 | 长文档、金融，要最高准确率 |

AA 分数取自 v2/v2.1 不同时间的快照，模型持续更新，用于看大致梯队，不要当精确排名。

## 六、对产品经理意味着什么

**适合用决策模型的场景**：问题固定、选项有限、调用量大、需要置信度来决定“自动处理还是转人工”。典型的有工单路由、内容审核、发票与订单匹配、线索打分、告警分级、智能体动作审批（执行前判断该不该做）、按难度把请求分给便宜或贵的模型。

**不适合的场景**：需要生成内容、多步推理、问题之间强依赖、或标签长期稳定且有大量标注数据（这时自己训练的分类器可能更便宜更准）。

**选型建议**：

1. **先用自己的数据测**。公开榜单分数差几分没有意义，口径还经常不一致。准备几百条带标注的真实样本，测准确率、校准度（模型说 90% 时是否真对 90%）和延迟。
2. **按“每百万任务”算账，别只看 token 单价**。长材料配多个问题时，有的厂商按每题重复计费，账单可以差好几倍。
3. **数据是否能出域决定路线**。代码、客户数据敏感时，优先看能私有部署的开源模型（aiXdecision、Clef、Drex）；否则 Jev、OpenAI、Google 的托管 API 上手最快。
4. **加一层统一接口**。品类才三个月，产品变化很快，Jev 甚至暂停了注册，设计时要能随时换供应商。
5. **用置信度设阈值，高风险留人工**。即使 99% 准确，每天一百万次调用也有一万次错误；信贷、招聘、医疗、保险等高风险决定不应由模型单独做，欧盟 AI 法案也有人工监督要求。

**如果你要在国内落地**：aiXdecision 是目前唯一明确面向软件工程、可私有部署且许可宽松的国产选项，值得在研发智能体或代码评审流程里做小范围 A/B 测试；但它刚发布，成绩全为自报，建议先用自己的仓库和规则复测。阿里的 Qwen-Audio-Jev 若官方资料属实，可关注语音场景。值得注意的是，Jev、微软、Cloudflare、Fastino 等多家产品据报道或自述都以阿里 Qwen 为底座。

## 七、尚未核实或存在疑问的地方

- Jev 基于 Qwen 的说法来自 Modaic 的推测，TypeSafe 未确认。
- aiXdecision 的全部成绩为厂商自测，参数量页面前后不一（4B / 5B）。
- Qwen-Audio-Jev 的资料来自推广性质的媒体稿，标注含 AI 生成内容，没找到官方技术报告。
- Microsoft-Decision-1.1 的 68 分、Fastino GLiDE 的 71.5 分、Nace AI 的 67.52 分来自厂商或媒体转述，我没能在 Artificial Analysis 页面上直接读到分数（页面图表数据抓取不到）。
- Artificial Analysis 的单模型页面显示 Luna Decisions 为 28 个模型中第 26 名，这是 12 月初的快照，排名会变。

## 来源

**综述与评测**

- [The rise of the AI decision model（TechTarget，2026-11-19）](https://www.techtarget.com/news/the-rise-of-the-ai-decision-model/875108/)
- [Artificial Analysis Decision Index v1.0（2026-10-13）](https://artificialanalysis.ai/articles/artificial-analysis-decision-index)
- [Artificial Analysis Decision Index v2（2026-11-08）](https://artificialanalysis.ai/es/articles/decision-index-v2)
- [Artificial Analysis 决策榜单](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index)
- [Google’s Gemini Decisions API Compared With Microsoft Decision 1, Jev, and OpenAI（Towards AI，2026-11-17）](https://pub.towardsai.net/googles-gemini-decisions-api-compared-with-microsoft-decision-1-jev-and-openai-85bcebb8125d)

**Jev**

- [Jev (AI model)（维基百科）](https://en.wikipedia.org/wiki/Jev_(AI_model))
- [Jev 1.14（AIML API 模型页）](https://aimlapi.com/models/typesafe-jev-1-14)
- [How much does Jev cost?（Flavio Copes，2026-10-09 更新）](https://flaviocopes.com/jev-pricing/)
- [Modaic 称 Jev 基于 Qwen（KuCoin 快讯，2026-11-26）](https://www.kucoin.com/news/flash/ai-firm-modaic-claims-jev-decision-model-is-based-on-alibaba-s-qwen)

**GPT-6 Luna Decisions**

- [GPT-6 Luna Decisions（OpenRouter）](https://openrouter.ai/openai/gpt-6-luna-decisions)
- [GPT-6 Luna (Decisions)（Artificial Analysis）](https://artificialanalysis.ai/decision-models/gpt-6-luna-decisions)
- [OpenAI Decisions API 预览（The New Stack）](https://thenewstack.io/openai-decision-api-luna/)
- [OpenAI Decisions API 全面开放（Unite.AI）](https://unite.ai/openai-makes-decisions-api-generally-available-with-gpt-6-luna)

**aiXdecision**

- [aiXcoder 开源 aiXdecision-4B 决策模型（网易号 / 机器之心，2026-12-11）](https://www.163.com/dy/article/LDSH0P2Q0511AQHO.html)
- [aiXcoder/aiXdecision-261115（Hugging Face）](https://huggingface.co/aiXcoder/aiXdecision-261115)
- [aixcoder-plugin/aiXdecision-4b（GitHub）](https://github.com/aixcoder-plugin/aiXdecision-4b)

**其他模型**

- [Introducing Clef（Cloudflare 博客，2026-10-01）](https://blog.cloudflare.com/clef-decision-models/)
- [Microsoft-Decision-1 推出（科技新报，2026-10-12）](https://technews.tw/2026/10/12/microsoft-introduces-microsoft-decision-1/)
- [Fastino GLiDE v1.2：宣称与核实（explainx.ai，2026-10-23）](https://explainx.ai/blog/fastino-glide-v1-2-decision-index-71-5-open-weights-26b-license-api-price-claimed-vs-verified-2026)
- [Nace AI Drex Max（Crypto Briefing，2026-11-06）](https://cryptobriefing.com/nace-ai-drex-max-decision-model/)
- [阿里千问音频团队发布 Qwen-Audio-Jev（搜狐，2026-11-30）](https://www.sohu.com/a/1108360116_122066679)
- [mccoysc/xDecision（Hugging Face）](https://huggingface.co/mccoysc/xDecision)
