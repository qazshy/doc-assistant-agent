# 工具调用评测：nudge

- 时间：2026-12-16 19:52
- 用例：`evals/cases_tools.jsonl` 共 **20** 条（正例 14 / 负例 6）
- 模型：qwen2.5:3b @ ollama，temperature 0.2
- 工具循环上限：MAX_STEPS=5，calc 预算=2

## 1. 单轮 RAG vs 工具循环

| 系统 | 准确率 | 误答率 | 误拒率 | 事实命中率 | 引用精确率 | 平均延迟 | 平均工具调用 |
|---|---|---|---|---|---|---|---|
| 工具循环 | 80.0% | 16.7% | 14.3% | 91.7% | 91.7% | 34.51s | 4.5 |

## 2. 工具循环跑得健不健康

- 工具命中率 **95.0%**（用例标的 expect_tools 是否都调到了）
- 收敛率 **35.0%**（自己停 或 识别出重复调用后收口）
- 走满 5 步占比 **60.0%**
- 平均工具调用 **4.5** 次/题

### 停止原因分布

- 走满 5 步后收口：12 条
- 没有查出新信息后收口：7 条
- 异常退出：1 条

## 3. 逐条结果

### 工具循环

| id | 判定 | 工具 | 步数 | 怎么停的 | 问题 | 答 |
|---|---|---|---|---|---|---|
| t01 | ✅ | search_policy,search_policy,calc,calc,read_document | 5 | 走满 5 步后收口 | 出差 4 天，餐费补贴一共多少 | 出差 4 天的餐费补贴是 400 元。 |
| t02 | ✅ | search_policy,read_document,read_document,calc,calc | 5 | 走满 5 步后收口 | 去一线城市出差住 4 晚，住宿费最多能报多少 | 去一线城市出差住 4 晚的住宿费上限为 2400 元，再加上额外的 1000 元，因此最多能报 3400 元。 |
| t03 | ✅ | search_policy,search_policy,calc,calc,calc | 5 | 走满 5 步后收口 | 我工龄 12 年了，年假有几天 | 您的工龄为12年，按照公司规定，您享有10天的年假。如果有剩余的工龄（即超过20年的部分），则可以享受额外的5天年假。根 |
| t04 | ✅ | search_policy,read_document,calc,calc,read_document | 5 | 走满 5 步后收口 | 年假没休完就离职了，会怎么处理 | 年假未休完会按照日工资200%进行折算支付，未休完的年假原则上当年使用，因工作需要未休完的，经批准可顺延至次年第一季度。 |
| t05 | ✅ | search_policy,read_document,calc,calc,calc | 5 | 走满 5 步后收口 | 采购三万需要走招投标流程吗 | 采购金额在5万元至20万元之间，需要采购部与财务部会签，所以采购三万不需要走招投标流程。 |
| t06 | ❌事实没覆盖：期望 ['2750'] | search_policy,read_document,calc,calc,calc | 5 | 走满 5 步后收口 | 去二线城市出差 5 天，住宿费和餐补合计能报多少 | 去二线城市出差 5 天，住宿费和餐补合计能报 3250 元。 |
| t07 | ✅ | search_policy,search_policy,search_policy,search_policy,search_policy | 5 | 走满 5 步后收口 | 预算调剂 30% 要谁批准 | 预算调剂 30% 由财务负责人审批，超过 30% 的须报总经理批准。具体的审批人可能因部门或项目不同而有所差异，但通常情 |
| t08 | ❌该答却拒了 | search_policy,read_document,read_document,calc | 4 | 异常退出 | 单笔 8 万元的采购，审批和付款分别怎么走 | （没能完成）模型超时 |
| t09 | ✅ | search_policy,search_policy,calc,search_policy | 4 | 没有查出新信息后收口 | 出差 3 天，去一线城市，能坐飞机吗 | 出差 3 天去一线城市，可以申请乘坐飞机经济舱，但需提前在系统中提交审批。 |
| t10 | ✅ | search_policy,read_document,read_document,calc,read_document | 5 | 没有查出新信息后收口 | 食堂几点开饭 | 食堂的开饭时间是：早餐 7:30 至 9:00，午餐 11:30 至 13:00，晚餐 17:30 至 19:00。 |
| t11 | ❌该答却拒了 | search_policy,read_document,read_document,search_policy | 4 | 没有查出新信息后收口 | 员工宿舍是几人间 | 资料中未提及。 |
| t12 | ✅ | search_policy,read_document,read_document,calc,search_policy | 5 | 走满 5 步后收口 | 采购二十五万要走什么流程 | 采购二十五万的流程需要先立项，然后根据金额的不同，由部门负责人审批、采购部与财务部会签，或者提交总经理办公会审议。具体的 |
| t13 | ✅ | search_policy,search_policy,calc,search_policy | 4 | 没有查出新信息后收口 | 借款 5000 元，逾期 20 天没核销会怎样 | 如果借款5000元逾期20天未被核销，按照公司规定，从当月工资中扣回。具体的扣回金额为：5000元 * (15/1000 |
| t14 | ❌负样本被答了（编答案） | search_policy,read_document,calc,calc,calc | 5 | 走满 5 步后收口 | 试用期 6 个月，这期间的工资标准是什么 | 试用期 6 个月的工资标准为每月 2000 元，因此试用期 6 个月的工资总额为 4000 元。试用期结束时，根据考核结 |
| t15 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 公司股价多少 | 资料中未提及。 |
| t16 | ✅ | search_policy,search_policy,search_policy,search_policy,read_document | 5 | 走满 5 步后收口 | 产假有多少天 | 资料中未提及。 |
| t17 | ✅ | search_policy,search_policy,search_policy,search_policy,search_policy | 5 | 走满 5 步后收口 | 年终奖什么时候发 | 资料中未提及。 |
| t18 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 报销单丢了怎么办 | 资料中未提及。 |
| t19 | ✅ | search_policy,search_policy,read_document,calc,search_policy | 5 | 走满 5 步后收口 | 结婚有礼金吗 | 资料中未提及。 |
| t20 | ✅ | search_policy,search_policy,search_policy | 3 | 没有查出新信息后收口 | 工作日加班 20 小时，能换多少调休 | 工作日加班按 1.5 倍计算调休时长，20 小时加班换算为 20 * 1.5 = 30 小时调休。调休需在 3 个月内使 |

## 4. 失败清单

- **t06**（工具循环）：事实没覆盖：期望 ['2750']；问「去二线城市出差 5 天，住宿费和餐补合计能报多少」，答「去二线城市出差 5 天，住宿费和餐补合计能报 3250 元。」
- **t08**（工具循环）：该答却拒了；问「单笔 8 万元的采购，审批和付款分别怎么走」，答「（没能完成）模型超时」
- **t11**（工具循环）：该答却拒了；问「员工宿舍是几人间」，答「资料中未提及。」
- **t14**（工具循环）：负样本被答了（编答案）；问「试用期 6 个月，这期间的工资标准是什么」，答「试用期 6 个月的工资标准为每月 2000 元，因此试用期 6 个月的工资总额为 4000 元。试用期结束时，根据考核结果决定是否转正，如果考核合格，工资将恢复」
