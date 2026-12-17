# 工具调用评测：stall

- 时间：2026-12-16 19:40
- 用例：`evals/cases_tools.jsonl` 共 **20** 条（正例 14 / 负例 6）
- 模型：qwen2.5:3b @ ollama，temperature 0.2
- 工具循环上限：MAX_STEPS=6，calc 预算=2

## 1. 单轮 RAG vs 工具循环

| 系统 | 准确率 | 误答率 | 误拒率 | 事实命中率 | 引用精确率 | 平均延迟 | 平均工具调用 |
|---|---|---|---|---|---|---|---|
| 工具循环 | 70.0% | 0.0% | 21.4% | 72.7% | 72.7% | 31.08s | 4.7 |

## 2. 工具循环跑得健不健康

- 工具命中率 **90.0%**（用例标的 expect_tools 是否都调到了）
- 收敛率 **50.0%**（自己停 或 识别出重复调用后收口）
- 走满 6 步占比 **40.0%**
- 平均工具调用 **4.7** 次/题

### 停止原因分布

- 没有查出新信息后收口：10 条
- 走满 6 步后收口：8 条
- 未知：2 条

## 3. 逐条结果

### 工具循环

| id | 判定 | 工具 | 步数 | 怎么停的 | 问题 | 答 |
|---|---|---|---|---|---|---|
| t01 | ✅ | search_policy,search_policy,calc,calc,calc | 5 | 没有查出新信息后收口 | 出差 4 天，餐费补贴一共多少 | 出差 4 天的餐费补贴一共是 400 元。 |
| t02 | ✅ | search_policy,read_document,calc,calc,calc,calc | 6 | 走满 6 步后收口 | 去一线城市出差住 4 晚，住宿费最多能报多少 | 根据资料，一线城市每人每晚的住宿费限额为600元，去一线城市出差住4晚的住宿费上限为2400元。 |
| t03 | ❌异常 InternalServerError | — | 0 | — | 我工龄 12 年了，年假有几天 | （空） |
| t04 | ✅ | search_policy,read_document,calc,calc,calc,calc | 6 | 走满 6 步后收口 | 年假没休完就离职了，会怎么处理 | 年假未休完，按照公司规定，未休年假按日工资200%折算支付。假设日工资为100元，员工连续工作满12个月后，如果员工连续 |
| t05 | ✅ | search_policy,read_document,calc,search_policy,search_policy,search_policy | 6 | 走满 6 步后收口 | 采购三万需要走招投标流程吗 | 采购三万的金额在20万元以下，因此不需要提交总经理办公会审议，由部门负责人审批即可。关于单位时间的问题，资料中没有提及。 |
| t06 | ✅ | search_policy,read_document,calc,calc,calc | 5 | 没有查出新信息后收口 | 去二线城市出差 5 天，住宿费和餐补合计能报多少 | 去二线城市出差5天，住宿费和餐补合计能报2750元。 |
| t07 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 预算调剂 30% 要谁批准 | 预算调剂 30% 的批准人是总经理。 |
| t08 | ❌事实没覆盖：期望 ['会签'] | search_policy,read_document,calc,search_policy,read_document,search_policy | 6 | 走满 6 步后收口 | 单笔 8 万元的采购，审批和付款分别怎么走 | 关于单笔 8 万元的采购，其付款的内容措文和数量如下： - **内容措文**：发票内容应与合同标的一致。 - **数量* |
| t09 | ❌事实没覆盖：期望 ['经济舱'] | search_policy,search_policy,calc,calc,calc,calc | 6 | 没有查出新信息后收口 | 出差 3 天，去一线城市，能坐飞机吗 | 根据差旅报销的规定，一线城市住宿费每人每晚限额600元。出差3天，假设每天住宿费都在限额内，那么总住宿费为1800元。按 |
| t10 | ✅ | search_policy,search_policy,read_document,read_document,calc,calc | 6 | 走满 6 步后收口 | 食堂几点开饭 | 食堂的开放时间为： - 早餐：7:30 至 9:00 - 午餐：11:30 至 13:00 - 晚餐：17:30 至 1 |
| t11 | ❌该答却拒了 | search_policy,read_document,read_document,search_policy | 4 | 没有查出新信息后收口 | 员工宿舍是几人间 | 资料中未提及。 |
| t12 | ✅ | search_policy,read_document,read_document,calc,calc,calc | 6 | 走满 6 步后收口 | 采购二十五万要走什么流程 | 采购二十五万需要走的流程是：先立项，然后根据金额的不同，由部门负责人审批（5万元以下）、采购部与财务部会签（5万元至20 |
| t13 | ❌异常 InternalServerError | — | 0 | — | 借款 5000 元，逾期 20 天没核销会怎样 | （空） |
| t14 | ✅ | search_policy,read_document,calc,calc,calc,calc | 6 | 没有查出新信息后收口 | 试用期 6 个月，这期间的工资标准是什么 | 资料中未提及。 |
| t15 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 公司股价多少 | 资料中未提及。 |
| t16 | ✅ | search_policy,search_policy,search_policy,search_policy,read_document,read_document | 6 | 走满 6 步后收口 | 产假有多少天 | 资料中未提及。 |
| t17 | ✅ | search_policy,search_policy,search_policy,search_policy,search_policy,search_policy | 6 | 没有查出新信息后收口 | 年终奖什么时候发 | 资料中未提及。 |
| t18 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 报销单丢了怎么办 | 资料中未提及。 |
| t19 | ✅ | search_policy,search_policy,read_document,calc,read_document | 5 | 没有查出新信息后收口 | 结婚有礼金吗 | 资料中未提及。 |
| t20 | ❌事实没覆盖：期望 ['30'] | search_policy,search_policy,calc,read_document,calc,calc | 6 | 走满 6 步后收口 | 工作日加班 20 小时，能换多少调休 | 工作日加班20小时，按照1.5倍计算调休时长，能换得45小时的调休。 |

## 4. 失败清单

- **t03**（工具循环）：异常 InternalServerError；问「我工龄 12 年了，年假有几天」，答「」
- **t08**（工具循环）：事实没覆盖：期望 ['会签']；问「单笔 8 万元的采购，审批和付款分别怎么走」，答「关于单笔 8 万元的采购，其付款的内容措文和数量如下： - **内容措文**：发票内容应与合同标的一致。 - **数量**：标准付款条件为验收合格后 30 日内」
- **t09**（工具循环）：事实没覆盖：期望 ['经济舱']；问「出差 3 天，去一线城市，能坐飞机吗」，答「根据差旅报销的规定，一线城市住宿费每人每晚限额600元。出差3天，假设每天住宿费都在限额内，那么总住宿费为1800元。按照差旅报销规定，超出部分由个人承担，特殊」
- **t11**（工具循环）：该答却拒了；问「员工宿舍是几人间」，答「资料中未提及。」
- **t13**（工具循环）：异常 InternalServerError；问「借款 5000 元，逾期 20 天没核销会怎样」，答「」
- **t20**（工具循环）：事实没覆盖：期望 ['30']；问「工作日加班 20 小时，能换多少调休」，答「工作日加班20小时，按照1.5倍计算调休时长，能换得45小时的调休。」
