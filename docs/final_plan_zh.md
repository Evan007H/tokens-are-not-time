# Team 21 期末计划与分工

更新：2026-11-30。本文件取代 [`team_plan.md`](team_plan.md)（11 月 7 日版）里的时间表和分工。

从现在到交付，组长 Xinyan Hu 主要负责 A100 上的实验运行、合并代码和最终提交；模块开发、分析、报告和展示由五位组员按模块认领完成。课程默认 4–5 人一组，我们有 6 人，所以工作量按"满足并略超课程要求"来安排（对照见 §9）。

**12/2（周三）前，每人做三件事：**

1. 读完本文件。
2. 在群里确认自己认领的模块（§4）和公共职责（§5），并填好文末的认领表。
3. 在 GitHub 用模板「模块认领与进度」开一个 issue，把自己模块的子问题清单贴进去。

## 1. 最终报告要回答的问题

和 proposal 一致：

> Token 数给出的 MAS 拓扑成本排名，在优化过的服务系统上还剩多少？哪些服务端优化能在准确率不变的前提下省下最多 GPU 时间？

老师评语要求的两个主指标：**每题 GPU 秒**（GPU-seconds per question）和**固定准确率下的 goodput**。

期中数据目前支持的主结论如下。期末要用 3 seeds、真 L4 和 goodput 去检验它，结果不支持就如实改写：

> 用 T1（依赖感知并发）、T2（缓存友好布局）和 FlashInfer 之后，把 A100 的 KV cache 限制到 L4 的大小（11 GiB）时，dense debate 比 sparse debate 便宜 15%，尽管 token 多 76%。

每个模块为这个结论提供一块证据：A 解释 token 为什么不等于时间；B 给出 goodput；C 证明 T2 不损失准确率；D 解释 T3 并在真 L4 上检验；E 说明 T1 的收益如何随规模变化。

## 2. 时间线

| 日期 | 事项 |
|---|---|
| 11/30（一）–12/2（三） | 认领模块、开 issue、读代码（§3 的阅读清单）。Tuo 和 Forrest 尽早申请 GCP L4 配额（审批可能要几天）。组长开始 A100 补跑（§6.2） |
| 12/4（五）前 | A1 统计工具合入 main；Haoxiang 把报告按模块拆成独立文件；各模块提交第一批 A100 运行请求，L4 跑通 smoke。第一次短会 |
| **12/6（日）23:59** | **最后一批 A100 运行请求**（大请求尽量早交） |
| **12/7（一）23:59** | **实验冻结**：A100 和 L4 的运行记录都已入库并上传 W&B，之后只允许修 bug 的重跑 |
| 12/8（二） | 第二次短会：看结果，决定报告里怎么讲 |
| 12/9（三）23:59 | 每人提交自己的结果小节和图（图由脚本生成）；Haoxiang 开始合稿 |
| 12/10（四）23:59 | 交叉审阅改完；README 和复现检查完成；每人写好 `CONTRIBUTIONS.md` 里自己的部分 |
| **12/11（五）** | **组长提交报告和代码；仓库和 W&B 对助教开放** |
| 12/12–12/16 | 展示 PPT（课程模板）和技术博客；12/15 或 12/16 全员计时彩排一次 |
| 12/17–12/23 | 期末展示：15 分钟加提问，每人讲自己的部分，具体时段等课程通知 |

只有 12/11 和 12/17–12/23 是课程规定的；12/6 和 12/7 是为了给组长留时间跑完、给报告留时间写而定的硬节点。其余日期是建议，可以按自己的节奏调整，但分析脚本和小节初稿最好边跑实验边写，不要都留到冻结之后。

## 3. 现状

### 已有的代码（不需要重写）

- `mas/`：四种拓扑（SC、dense MAD、sparse MAD、MoA）；三种调度（`sequential`、`round`，以及 T1 即 `dag`）；两种布局（`baseline`，以及 T2 即 `shared`）；异步客户端；闭环负载和 Poisson 开放负载（`arrival_rate`，还没有配置用过）；指标汇总。
- `scripts/run_suite.py`：读 `configs/*.yaml`，启动 vLLM，预热，清空前缀缓存，运行并记录。每次运行自动保存配置、逐调用记录、逐题结果、引擎计数器和 NVML 采样，并写入 W&B。
- `scripts/analyze.py`、`make_tables.py`、`make_figures.py`、`nsys_summary.py`：汇总表、配对 McNemar 检验、图、Nsight 汇总。

### 已有的数据

151 次正式运行在 `results/runs/`。W&B 项目：https://wandb.ai/xinyanhu2773-columbia-university/tokens-are-not-time 。

### 期中结论

条件：A100-SXM4-80GB，vLLM 0.32.0，Qwen3-4B-Instruct-2507 BF16，N = 6，R = 3。

- **单 job**：batch 为 1 的 decode 占 job 时间的 95–99%；Nsight 显示 77% 的 kernel 时间是 GEMM。T1 让 job 快 3.7–4.9 倍。
- **32 jobs**：瓶颈转到 KV cache，注意力占 57% 的 kernel 时间。
  - T1 使 SC、MoA、sparse MAD 的每题 GPU 秒降低 33–58%，dense MAD 只降 10%（KV 溢出）。
  - 在 T1 基础上，T2 让 dense MAD 再降 44%；换成 FlashInfer 后，debate 和 MoA 再降 30–41%。
- **11 GiB 下（FlashInfer）**：dense MAD + T2 比 sparse MAD 便宜 15%（1.94 vs. 2.28 GPU-s/q），token 多 76%。
- **准确率**：T1 与 baseline 的 30 个配对检验没有发现显著差异；T2 和 FP8 的检验还是初步的。

### 缺口（期末要补）

1. 还只有 1 个 seed 的配置：APC off、FP8 KV、FA2 在 11 GiB 下、MMLU-Pro 的 baseline、round 调度消融、规模扫描、Nsight，以及 11 GiB FlashInfer 下的 dense T1、MoA、SC。由组长补跑（§6.2）。
2. 成本模型（proposal O1）没做 → 模块 A。
3. Goodput（老师要求的主指标之一）没做 → 模块 B。
4. 准确率只有显著性检验，没有置信区间和等价检验 → 模块 A、C、D。
5. 能耗只记录了、没分析 → 模块 B。
6. 真 L4 没跑 → 模块 D。proposal 和老师评语说的都是单 L4 研究；我们现在用 A100 加 11 GiB 上限来模拟，只模拟了 KV 容量，没模拟带宽和算力。
7. N、R 扫描只有 T1、只有 1 个 seed → 模块 E。
8. Proposal 承诺的三个演示（调用时间线对比、成本 notebook、一条命令复现主图）都还没做 → 模块 E、模块 A、复现负责人。
9. 报告还是期中稿 → §8。

### 上手阅读清单（约 2 小时）

1. `README.md`、`report/main.pdf`（期中报告）、`report/Team21_Midpoint_Report.pptx`（期中 PPT）。
2. 代码按这个顺序读：`configs/midterm_throughput.yaml` → `scripts/run_suite.py` → `mas/driver.py` → `mas/topologies.py` → `mas/prompts.py`。
3. 在自己电脑上装分析环境（§6.6），跑一次 `python scripts/analyze.py`。

## 4. 模块（每人认领 1 个）

认领规则：

- 每人认领 1 个模块和 1 项公共职责（§5）。"建议人选"沿用 proposal 里写的角色，期中 PPT 的 Future Work 页也是按这个写的。想互换，请在 12/2 前在群里商量好。
- 子问题标有 **[必做]** 或 **[加分]**。五个模块的必做项全部完成，就满足课程要求并略有超出；加分项在第一次短会上决定做不做。
- 每个子问题都写成"要回答的问题 + 用什么测量回答"。完成标准统一见 §7。

| 模块 | 主题 | 建议人选 | GPU 需求 | 报告小节 | 展示 |
|---|---|---|---|---|---|
| A | 统计方法与成本模型 | Haoxiang Guo | 不需要 | Cost model；Tokens vs. time | tokens vs. time、成本模型、结论 |
| B | 开放负载下的 goodput 与能耗 | Zixuan Lu | A100 代跑约 30 h | Goodput；Energy | 负载下的 goodput 与能耗 |
| C | T2 布局、质量验证与前缀缓存 | Chenrui Yan | A100 代跑约 5 h | T2 | T2 与质量验证 |
| D | T3 剖析与真 L4 跨平台验证 | Tuo Zhang | A100 代跑约 1 h；GCP L4 约 20 h | Profiling 方法；T3；Cross-platform | profile、A100 vs. L4 |
| E | T1 的规模、延伸与演示 | Forrest Zhu | A100 代跑约 10 h | T1 | T1 与时间线演示 |

### 模块 A：统计方法与成本模型（建议：Haoxiang Guo）

为什么重要：直接回答"token 为什么不等于时间"，同时给全组提供统一的统计工具，其他模块从 12/4 起都要用。不需要 GPU，全部用 `results/runs/` 里的记录。

- **A1 [必做，12/4 前合入] 统一统计工具 `scripts/stats.py`**
  - 3 seeds 的均值 ± 标准差；按题目重采样的 95% bootstrap 置信区间（比较两种配置时用配对差值）。
  - 准确率：每个 seed 做配对 McNemar 检验，再给出合并 3 个 seed 后的准确率差值及其 95% CI。Holm 校正按优化分族做（T1、T2、FlashInfer、FP8 各一族），不同优化的检验不要混在一起校正。
  - 等价检验（TOST）：给定事先定好的容差（例如 ±3 个百分点），判断准确率差异是否在容差之内。
  - 输出 CSV 和 LaTeX 表，在 README 里写用法。
- **A2 [必做] 成本模型 `scripts/cost_model.py`**（proposal 的 O1）
  - 问题：哪些可测量的量能预测每题 GPU 秒？比"总 token 数"和"API 价格"准多少？
  - 做法：特征可用未命中缓存的 prefill token、decode token、平均 decode 上下文长度、并发数、注意力后端等。按配置分组，一半拟合、一半测试；不要按运行随机划分，否则同一配置的不同 seed 会同时出现在训练集和测试集里。
  - 报告测试集的 MAPE 和 R²；用 Kendall τ 比较三种指标（模型预测、token 数、API 价格）给出的拓扑排名与实测排名。
- **A3 [必做] 主图和成本 notebook**
  - "tokens vs. GPU time"主图的最终版：所有配置 3 seeds，带误差线；写清楚排名在哪些条件下翻转。
  - `notebooks/cost_explorer.ipynb`（proposal 承诺的演示）：选拓扑、N、R 和配置，显示 token 数、实测 GPU 秒和成本模型的预测。
- **A4 [加分] 成本模型能否外推**：用模块 D 的 L4 数据当测试集；可选再加 Qwen3-8B 的数据（请组长跑 5 个左右配置）。

依赖：组长 12/3 前后补完 seed；最终拟合在 12/7 实验冻结之后。

### 模块 B：开放负载下的 goodput 与能耗（建议：Zixuan Lu）

为什么重要：goodput 是老师点名要的第二个主指标，目前完全没有。

- **B1 [必做] 开放负载实验 `configs/final_openloop.yaml`**
  - driver 已支持 Poisson 到达：在 workload 里设 `arrival_rate`（每秒到达的题数）即可，不设 `concurrency`。
  - 到达率按闭环吞吐 μ（约等于 1 / 每题 GPU 秒）取 0.25μ 到 1.0μ，共 5–6 档。
  - 建议矩阵：
    - SC、dense MAD T1、dense MAD T1+T2、sparse MAD T1、MoA T1，均用 FlashInfer BF16、全量 KV；
    - dense MAD T1+T2 和 sparse MAD T1 再跑一组 11 GiB；
    - dense 和 sparse 的 baseline（sequential，FA2）作为优化前的对照；
    - 3 seeds。
  - 注意：低到达率的运行很慢（n 道题在 0.25μ 下要约 4n/μ 秒），低档可以少放一些题。整体约 30 A100 小时。
  - 先用 30 题、2 档到达率提一次 smoke 请求，确认设置合理。
- **B2 [必做] goodput 分析 `scripts/goodput.py`**
  - 先定 job 级延迟目标（SLO），在看结果前写进 issue。例如固定 60 秒，或同拓扑单 job JCT 的 3 倍，要说明理由。
  - goodput = 单位时间内在 SLO 内完成的题数。"固定准确率"有两种做法，选一种并写明：只比较准确率已通过 A1 等价检验的配置；或者只计答对的题。
  - 产出：每个拓扑和优化组合在满足 SLO 时能承受的最大到达率，以及这个排名和 token 排名的对比。
- **B3 [必做] 能耗分析**：所有主配置的每题焦耳和每 token 焦耳（NVML 能量计数器已记录在每次运行里）。要回答：最快的配置是否也最省电？能耗排名和 token 排名是否一致？
- **B4 [加分] 关键路径优先调度（T1 的延伸）**
  - vLLM 支持优先级调度：引擎参数 `scheduling_policy: priority`，请求里带 `priority` 字段，数值小的先处理。开工前先查 0.32.0 文档确认。
  - 做法：让后面轮次的调用优先，使在途的 job 先完成，同时留在 KV 里的上下文更少。
  - 在 32 jobs 闭环和开放负载拐点附近，与 T1 比较 JCT p95 和每题 GPU 秒。

### 模块 C：T2 布局、质量验证与前缀缓存（建议：Chenrui Yan）

为什么重要：T2 改了 prompt，只有证明准确率没有变差，省下的时间才算数；期中还发现 T2 让回答变长了。

- **C1 [必做] T2 的准确率验证**
  - GSM8K 和 MMLU-Pro 各 300 题 × 3 seeds。GSM8K 已有；MMLU-Pro 的 baseline 只有 1 个 seed，由组长补跑。
  - 用 A1 做配对检验、准确率差值 95% CI 和等价检验；容差在看结果前写进 issue。
  - 结论写成"在 ±X 个百分点内等价"或"数据不足以判断"，不写"准确率不变"。
- **C2 [必做] 修复"重新解题而不是修改"**
  - 现象：单 job 下 T2 的输出 token 多 17%，job 慢 5%。
  - 做法：在 `mas/prompts.py` 里加 2–3 个新的 `layout` 取值。例如在 agent 专属的后缀里写明"上面 Agent k 的回答就是你上一轮的回答，请在它的基础上修改"，这样不会破坏共享前缀；也可以试长度约束。
  - 测量：输出 token、单 job JCT、32 jobs 的每题 GPU 秒、前缀命中率、准确率。T2 和 baseline 作为对照组，写在同一个配置文件里一起跑。
  - 无 GPU 自测：写 `scripts/prefix_check.py`，用 HF tokenizer 对同一轮各 agent 的 prompt 分词，计算公共前缀长度，确认共享块没有被破坏。
- **C3 [必做] 前缀缓存与拓扑**
  - 11 GiB 下各拓扑的命中率、KV 峰值占用和抢占次数，解释"sparse MAD token 少却更贵"。数据大部分已有，组长补完 seed 后分析。
  - sparse MAD 的两种路由：ring（固定邻居）和 random（每轮随机邻居，代码已支持 `routing: random`），比较 GPU 时间、命中率和准确率。

### 模块 D：T3 剖析与真 L4 跨平台验证（建议：Tuo Zhang）

为什么重要：一是解释 FlashInfer 和 FP8 为什么有效或无效；二是在真 L4 上检验主结论，兑现 proposal 和老师评语里"单 L4 研究"的承诺。这也对应课程项目方向 03：同一负载在两种平台上的表现，以及由哪个资源解释差别。

- **D1 [必做] Nsight：FlashInfer 快在哪里**
  - 32 jobs 下 FlashInfer BF16 和 FlashInfer FP8 的 kernel 时间占比，与已有的 FA2 profile 对比。
  - 组长用 `--nsys-output` 代跑，并运行 `scripts/nsys_summary.py`，把汇总 JSON 提交到仓库；需要原始 `.nsys-rep` 文件时放共享网盘。
- **D2 [必做] FP8 KV：省下的内存值不值**
  - FP8 能多放多少 KV（服务日志里的 KV 容量 token 数），对速度和准确率有什么影响（3 seeds）。准确率对照 FlashInfer BF16，而不是对照 FA2 baseline。
  - 期中单 seed 数据里，FP8 让 debate 快 6–21%（全量 KV 下的 dense MAD + T2 例外，慢 18%），却让 SC 和 MoA 慢 4–15%；MoA 在 11 GiB 下 BF16 缓存也满了，FP8 仍然更慢。补 seed 后先确认这些现象是否稳定，再用 profile 解释。
- **D3 [必做] 真 L4 跨平台（GCP，见 §6.5）**
  - 核心矩阵：
    - 32 jobs：dense T1、dense T1+T2、sparse T1、MoA、SC，FA2 和 FlashInfer（BF16）；
    - 单 job：dense 和 SC 的 baseline vs. T1；
    - 约 150 题（单 job 约 20 题），2–3 seeds，约 20 L4 小时。
  - 要回答：
    - (a) "A100 + 11 GiB 上限"是否复现了 L4 的 KV 状态（KV 容量、峰值占用、抢占次数）？
    - (b) dense MAD + T2 与 sparse MAD 的排名在 L4 上是否成立？
    - (c) 两台机器的差距由哪个资源解释：显存带宽（约 0.3 vs. 2.0 TB/s）、算力，还是 KV 容量？
  - 第一批 L4 运行完成后，更新 §6.4 里的 L4 时间估计。
- **D4 [加分] L4 上的 FP8 KV**：L4 的 tensor core 原生支持 FP8，结果可能和 A100 不同。

### 模块 E：T1 的规模、延伸与演示（建议：Forrest Zhu）

为什么重要：T1 是收益最大、最直观的优化；proposal 承诺了 N ∈ {4, 6, 8}、R ∈ {2, 3, 4} 的扫描和演示。

- **E1 [必做] 规模与空闲时间**
  - 32 jobs 下 T1 的扫描已有（1 seed，组长补到 3 seeds）。
  - 新增单 job 下 baseline vs. T1 的扫描：dense MAD 和 sparse MAD，N ∈ {4, 8}（R = 3）及 R ∈ {2, 4}（N = 6），30 题，3 seeds，约 9 A100 小时。
  - 要回答：
    - T1 的加速是否随 N 增长？什么时候不再增长（batch 变大后从带宽受限转向算力受限）？
    - job 时间里 prefill、decode、idle 的占比如何随 N 和 R 变化（`phase_*` 指标已记录）？
- **E2 [必做] quorum 调度（T1 的延伸）**
  - 做法：下一轮（或 MoA 的下一层）在 N 个上游中先完成 k 个时就开始，不等最慢的 agent。在 `mas/topologies.py` 和 `mas/driver.py` 里实现 k-of-N 依赖。
  - 先做 MoA（聚合器只等 k 个 proposer），debate 可选。
  - 测量：单 job JCT、32 jobs 的每题 GPU 秒、准确率（用 A1），k 取 4 和 5（N = 6）。
  - 注意：读哪 k 个取决于完成顺序，结果会受负载影响，报告里要说明。
- **E3 [必做] 时间线演示（proposal 承诺）**
  - 写 `scripts/timeline.py`，从 `calls.jsonl.gz` 画出单个 job 里每个 agent 的时间线（排队、prefill、decode），baseline 和 T1 并排。
  - 产出两份：报告里的一张图，以及展示用的动画或录屏（现场演示失败时的备份）。
- **E4 [加分] MoA 流式聚合**：借鉴 staircase streaming 的思路，让聚合器在 proposer 写完之前就开始读部分输出。

## 5. 公共职责（每人 1 项）

| 职责 | 建议人选 | 内容 |
|---|---|---|
| 报告总编 | Haoxiang Guo | 12/4 前把 `report/sections/results.tex` 按模块拆成独立文件，各人只改自己的文件；统一术语、图表风格和每个数字的条件说明；写摘要和结论，更新引言；12/9 开始合稿，12/10 定稿 |
| 实验记录与 W&B（占总分 20%） | Zixuan Lu | 做给助教看的 W&B dashboard（按 suite 分组，含主图和配置表）；所有新运行都上传；GCP 上的运行也要进同一个项目（把组员加进 W&B team，或写 `scripts/wandb_from_records.py` 从 `results/runs` 补传）；12/11 前确认助教能打开 |
| 复现与 README（代码与复现占 25%） | Tuo Zhang | README 最终版：安装、每个 suite 怎么跑、GPU 时间参考，以及一条命令复现主图的 `scripts/reproduce_figures.sh`。在 GCP L4 这台新机器上按 README 从零装环境、跑 smoke，把遇到的问题修进 README |
| 展示统筹 | Forrest Zhu | 拿到课程的展示模板；12/12 前定好每人 2–3 页的结构；整合 PPT；组织 12/15 或 12/16 的彩排；准备演示和录屏备份 |
| 加分项与技术博客 | Chenrui Yan | 12/16 前发布一篇技术博客（基于报告，附仓库链接），全员审阅；整理"公开可复用工具"需要的 README 段落（别人如何用本仓库测自己的 MAS 拓扑） |

## 6. GPU 怎么用

### 6.1 原则

- 同一组前后对比只能来自同一平台、同一后端、同一个配置文件。A100 的数字只来自组长的 A100，L4 的数字只来自模块 D 的 L4。
- 新实验默认用 FlashInfer BF16（引擎参数 `attention_backend: FLASHINFER`，期中最好的配置）。对照组写在同一个配置文件里一起跑，不和期中的旧数据跨 suite 比较。

### 6.2 组长的 A100 补跑（不需要组员参与）

12/1 开始，约 25 A100 小时，3 张卡并行一两天能跑完。下列 suite 都用 `--repeat 3 --skip-existing` 重跑，已有的 seed 会自动跳过：

```bash
python scripts/run_suite.py configs/<suite>.yaml --gpu <N> --repeat 3 --skip-existing
```

| suite | 补到 3 seeds 的内容 |
|---|---|
| `midterm_latency` | APC off 的 4 个 baseline；sparse MAD 的 round 调度 |
| `midterm_throughput` | APC off 和 11 GiB（FA2）下的全部 9 个 workload |
| `midterm_mmlupro` | APC on 下 dense 和 sparse 的 baseline；APC off 全部 |
| `midterm_fp8kv` | FP8 的全量和 11 GiB 全部；11 GiB FlashInfer 下的 dense T1、MoA、SC |
| `midterm_scaling` | 全部 13 个 workload |

### 6.3 A100 代跑流程（组员的新实验）

1. 在自己的分支写好代码和 `configs/final_<主题>.yaml`。
2. 跑 smoke：

   ```bash
   python scripts/run_suite.py configs/final_<主题>.yaml --gpu 0 --n-questions 3 --no-wandb
   ```

   没有 GPU 的话，在请求里勾选"请先跑 smoke"，组长先跑这一步（几分钟）。
3. 用模板「A100 运行请求」开 issue，写明：
   - 分支和 commit；
   - 配置文件和完整命令；
   - 运行次数 × 预计分钟（用 §6.4 的表估算）；
   - 跑完要检查什么（例如 GSM8K 准确率应在 0.88–0.95 之间）；
   - 优先级。
4. 组长尽量在 24 小时内开跑。跑完把 `results/runs/` 下的记录提交到 main，上传 W&B，在 issue 里回复 commit 和链接。
5. **12/6（日）23:59 是最后一批请求，12/7（一）23:59 实验冻结。** 尽早提交小请求，不要攒成一个大请求。

### 6.4 GPU 时间参考

A100 上单次运行的实测分钟数（期中数据，不含每个配置文件 3–5 分钟的启动和预热）：

| 设置 | SC | dense MAD | sparse MAD | MoA |
|---|---|---|---|---|
| 1 job，50 题 GSM8K，baseline | 11 | 29 | 28 | 24 |
| 1 job，50 题 GSM8K，T1 | 2 | 7（+T2：7） | 6 | 6 |
| 32 jobs，300 题 GSM8K，baseline，FA2 | 3 | 26 | 16 | 13 |
| 32 jobs，300 题 GSM8K，T1，FA2 | 1 | 22（+T2：13） | 10 | 7 |
| 32 jobs，300 题 GSM8K，T1，FlashInfer | 1 | 14（+T2：8） | 7 | 5 |
| 32 jobs，300 题 MMLU-Pro，T1，FA2 | 0.5 | 4（+T2：2.5） | 2.4 | 1.7 |

L4（估计值，D3 第一批运行后更新）：单 job 的 decode 受显存带宽限制，预计比 A100 慢 5 倍左右；32 jobs 预计慢 3–6 倍。

总预算：

- A100 约 80 小时：补跑约 25、B 约 30、C 约 5、D 约 1、E 约 10、加分项约 10。组长的机器目前有 3 张空闲 A100，GPU 时间够用；真正的瓶颈是请求能否按时提交。
- L4 约 20 小时，约合 $15–20。

### 6.5 GCP L4（模块 D 主用，Forrest 备用）

- **配额和额度**：
  - 每人有一张 $100 的 Google Cloud coupon，兑换说明在 CourseWorks。
  - **今天就申请 GPU 配额。** 新项目的 GPU 配额通常是 0，需要在 IAM & Admin → Quotas 里申请 "GPUs (all regions)" = 1，以及所在区域的 "NVIDIA L4 GPUs" = 1。审批可能要几小时到几天，所以 Tuo 和 Forrest 都尽早申请，先批下来的人用。
- **机型和环境**：
  - g2-standard-8（1×L4，32 GB 内存），系统盘不小于 100 GB。
  - 驱动要支持 CUDA 13（`nvidia-smi` 右上角显示 CUDA Version ≥ 13.0），因为 `requirements.txt` 里的 vLLM 0.32.0 用的是 CUDA 13.0 版的 PyTorch。
- **费用**：
  - 按需价约每小时 $0.7–0.9（以控制台报价为准），$100 够用 100 小时以上。
  - 不用时停止实例（磁盘仍会少量计费）。
  - Spot 实例便宜但会被回收，只用于能重跑的短任务。
- **配置和记录**：
  - L4 上不要设 `kv_cache_memory_bytes`：L4 本身的 KV 预算正是我们要检验的对象。
  - suite 名里带 `l4`（例如 `final_l4_throughput`）。跑完把 `results/runs/` 下的记录提交到自己的分支。
- **拿不到 L4 时**：如果 12/4 还拿不到 L4，改用 Columbia 计算集群（申请方式见 CourseWorks）上的任意一种非 A100 GPU 作为第二平台。仍然不行，D3 就在报告里写明原因，D 的其他必做项照常完成。

### 6.6 没有 GPU 时怎么开发

- **分析类工作**（A 全部、B2、B3、C3、D2 的分析部分、E1 的分析、E3）直接用仓库里的运行记录，在笔记本电脑上就能做：

  ```bash
  pip install -r requirements-analysis.txt   # 不含 vLLM
  python scripts/analyze.py
  ```

- **改 prompt**（C2）：先离线检查生成的 prompt 和共享前缀长度，再提 smoke 请求。
- **改调度**（B4、E2）：在 GCP L4 上自测，或者提 smoke 请求（3 题，几分钟）。

## 7. 工作规范与完成标准

### 完成标准

每个子问题都要满足：

1. 代码通过 PR 合入 main，至少有一位组员审阅过。审阅轮换：Haoxiang 审 Zixuan，Zixuan 审 Chenrui，Chenrui 审 Tuo，Tuo 审 Forrest，Forrest 审 Haoxiang。
2. 实验来自 `scripts/run_suite.py` 的运行记录，在 `results/runs/` 和 W&B 里都能找到；用到的配置文件放在 `configs/final_*.yaml`。
3. 图表由脚本从运行记录生成，放在 `report/figures/`，不手工改数字。
4. 报告里的每个数字都写明 GPU、后端、KV dtype、数据集和题数、并发、seed 数。3 seeds 的结果报均值 ± 标准差，或 95% CI。
5. 准确率结论用 A1 的工具得出，写"配对检验未发现显著差异"或"在 ±X 个百分点内等价"，不写"准确率不变"。
6. 写明这个结论在什么条件下不成立（课程要求明确写出局限）。

### 代码

- 在自己的分支上开发（如 `B-openloop`），通过 PR 合入 main。
- 用自己的 GitHub 账号提交，并确认 git 里配置的邮箱已绑定到该账号（用 `git config user.email` 查看），否则 commit 不会算到你名下。
- 改共享文件（`mas/driver.py`、`mas/prompts.py`、`mas/topologies.py`、`scripts/run_suite.py`）之前先在群里说一声。改动要保持现有配置的行为不变：新功能用新的参数值来开启。
- 只提交你自己负责的生成文件。`results/tables/all_runs.csv` 这类汇总表由组长在合并运行后统一重新生成，避免冲突。

### 写作

报告用英文，IEEE 会议格式，LaTeX 源文件在 `report/`。可以导入 Overleaf 编辑，最终以仓库里的版本为准。

### 沟通

- 日常在微信群里沟通。
- 每人在自己的模块 issue 里，有进展时更新一行（至少每周两次）。
- 12/4 前后和 12/8 各开一次 20 分钟短会。
- 有分歧时，用能判定它的最小实验来解决；否则由模块负责人决定，组长拍板。

### AI 工具

按课程政策使用；如需披露，写在个人贡献说明里。

### 个人贡献

commit 历史和 `CONTRIBUTIONS.md` 都是评分依据。12/10 前，每人在 `CONTRIBUTIONS.md` 里写自己的一段：负责的模块和子问题、写的代码文件、报告小节、展示部分。

## 8. 报告和展示分工

### 报告

按课程要求的 7 个部分分工：

| 部分 | 文件 | 主笔 |
|---|---|---|
| Abstract | `abstract.tex` | Haoxiang |
| Introduction（背景、动机、相关工作） | `intro.tex` | Haoxiang（在期中稿基础上更新） |
| Model and data | `setup.tex` 前半 | Zixuan |
| Training and profiling methodology（实验设置、工具、记录方式） | `setup.tex` 后半 | Tuo（profiling、两种平台）；Zixuan（负载生成、W&B、能耗测量） |
| Performance-tuning methodology（用了哪些技术、为什么） | `method.tex` | Forrest（T1）、Chenrui（T2）、Tuo（T3） |
| Experimental results | `results_*.tex`（按模块拆分） | 各模块负责人 |
| Conclusion（结论、局限、后续工作） | `conclusion.tex` | Haoxiang 主笔，每人提供自己模块的局限 |

组长 12/10 通读全文。

### 展示

15 分钟加提问，每人都讲：

| 顺序 | 内容 | 人 | 时长 |
|---|---|---|---|
| 1 | 问题、动机、实验设置 | Xinyan | 2 分钟 |
| 2 | Profile：时间花在哪里；A100 vs. L4 | Tuo | 2.5 分钟 |
| 3 | T1 与时间线演示 | Forrest | 2.5 分钟 |
| 4 | T2 与质量验证 | Chenrui | 2.5 分钟 |
| 5 | 负载下的 goodput 与能耗 | Zixuan | 2.5 分钟 |
| 6 | Tokens vs. GPU time、成本模型、结论 | Haoxiang | 2.5 分钟 |

提问环节，每人回答自己模块的问题。

## 9. 这个工作量与课程要求的对照

| 课程要求（评分占比） | 我们的交付 | 超出要求的部分 |
|---|---|---|
| 技术贡献与方法（25%）：profile → 1–3 项优化 → 复测 → 质量验证 → 解释 | 3 项优化都由 profile 选出，在两个数据集、四种拓扑上，用闭环和开放负载复测 | 3 seeds，加上 CI 和等价检验；真 L4 作为第二平台；能预测 GPU 时间的成本模型 |
| 代码与复现（25%） | README、配置文件、一条命令复现主图 | 在一台新机器（GCP L4）上按 README 实际复现 |
| 实验记录（20%） | 所有运行都在 W&B，带硬件、dtype、并发、预热和重复次数 | 每次运行还保存逐调用记录和逐题结果 |
| 报告（15%） | IEEE 格式，覆盖课程要求的 7 个部分 | 每个结论都写明适用范围 |
| 展示（10%） | 15 分钟，6 人都讲 | 调用时间线演示、成本 notebook |
| 加分（最多 10%） | 技术博客（发布链接）；公开可复用的测量工具（本仓库） | |

## 10. 组长负责的事

- A100：§6.2 的补跑；处理运行请求；代跑 Nsight。
- 合并 PR（审阅由组员轮换完成），维护 main 上的运行记录和汇总表。
- 12/11 提交；提交前把 GitHub 仓库和 W&B 项目对助教开放。
- 讲展示的第 1 部分；12/10 通读报告。

## 11. 不做的内容

- **多 GPU 路由和张量并行**（proposal O3 的前半部分）：老师评语建议作为可选，时间不够。
- **CacheBlend / LMCache**：期中的 profile 显示瓶颈在 decode 和注意力，而不在重算的 prompt，所以 T3 换成了注意力后端加 FP8 KV（期中报告已说明）。
- **不再增加拓扑、数据集或模型**：课程强调范围要小。Qwen3-8B 只作为 A4 的加分数据。

## 12. 风险与应对

| 风险 | 应对 |
|---|---|
| GCP 配额批不下来 | 两人同时申请；12/4 仍没有，就按 §6.5 的备选方案 |
| 运行请求晚交 | 12/6 之后的请求不保证能进报告；尽早提交小请求 |
| 结果和期中结论相反（例如 L4 上排名不翻转，或 T2 显著降低准确率） | 如实报告，这本身就是结论；不挑数据 |
| 进度落后 | 短会上调整：先砍加分项，再缩小必做项的矩阵（少一档到达率、少一个变体） |
| 合并冲突 | 只改自己模块的文件；改共享文件前先打招呼 |

## 附录：认领表（12/2 前填好）

| 模块 | 认领人 | 公共职责 | 模块 issue |
|---|---|---|---|
| A 统计方法与成本模型 | | | |
| B goodput 与能耗 | | | |
| C T2 与质量验证 | | | |
| D T3 剖析与 L4 | | | |
| E T1 扩展与演示 | | | |

组员的 GitHub 账号：HaoxiangGGGuo（Haoxiang Guo）、LucyZixuanLu（Zixuan Lu）、ychenrui（Chenrui Yan）、TuoZhang0902（Tuo Zhang）、forrzhu（Forrest Zhu）。
