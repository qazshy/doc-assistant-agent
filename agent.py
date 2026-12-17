r"""工具调用循环：把「查一次 → 答一次」升级成「模型自己决定查什么、查几次、要不要算」。

为什么手写循环而不用 LangChain：
这个循环只有几十行，LangChain 会把它埋进抽象层，而面试被问「为什么用」时
只能答「教程都这么写」。这里用的是 LiteLLM 原生的 OpenAI tools 协议，
换模型不用改代码（qwen2.5:3b 的 capabilities 里带 tools，本地就能跑）。

和 rag_lite 的关系：
    rag_lite 是单轮基线，agent 是它的升级版。两者共用同一个 Retriever 和同一套拒答原则，
    所以可以在同一批用例上直接对比「加循环到底值不值」。

跑法：
    .\.venv\Scripts\python.exe agent.py                     # 跑几条示意问题
    .\.venv\Scripts\python.exe agent.py "出差4天餐补一共多少"   # 问一句
"""

import json
import re
import sys

from config import MODEL, BASE_URL, API_KEY      # 必须早于 litellm 导入，见 config.py
import rag_lite

MAX_STEPS = 3           # 最多几轮工具调用。实测 3 步和 4、5 步准确率打平，延迟差一半
SEARCH_TOP_K = 3
CALC_BUDGET = 2          # 一道题最多调两次 calc，逼它一次把式子写全
MAX_RESULT_CHARS = 1200  # 单个工具结果塞回上下文的长度上限，防止小模型上下文爆掉


# ---------------- 工具定义（OpenAI tools 格式） ----------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "按关键词在公司制度文档里检索，返回最相关的几段原文和它们的文件名、小节名。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索词。用文档里的正式说法，例如「住宿费上限」「年休假」「开放时间」",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "读某份制度文档。只给 file 时列出它的全部小节；再给 section 时返回那一节的原文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "文件名，例如 差旅报销.md"},
                    "section": {"type": "string", "description": "小节名，例如 一、住宿费上限。可不填"},
                },
                "required": ["file"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "做四则运算。问题里需要乘、加、求合计时用它，不要自己心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "只含数字和 + - * / % ( ) 的算式，例如 4*600"}
                },
                "required": ["expression"],
            },
        },
    },
]

SYSTEM = (
    "你是公司制度问答助手。回答前先查资料，不要凭记忆回答。\n"
    "你可以用三个工具：search_policy 检索、read_document 读原文、calc 算数。\n"
    "规则：\n"
    "1. 问题涉及金额、天数、档位时，先 search_policy 查到原文再答。\n"
    "2. 需要计算（乘、加、合计）时调用 calc，不要自己心算。把完整算式一次写完，"
    "例如 5*450+5*100，不要把中间结果再拿去算第二遍。算式里的数字只能来自问题或资料，"
    "不要自己编一个算式出来。\n"
    "3. 检索没结果或者结果不相关时，换一种说法再查一次——用文档里的说法，"
    "比如问「开饭」就改查「开放时间」，问「几人间」就改查「住宿标准」。\n"
    "4. 需要同时看两份文档时，查两次。\n"
    "5. 资料确实没有涉及这个问题时，只回复这一句：资料中未提及。"
    "不许用常识或行业惯例补，哪怕你觉得那个答案很标准。\n"
    "6. 回答里出现的每个数字都必须能在上面的工具结果里找到；找不到就说明资料没有，按第 5 条处理。\n"
    "7. 拿到资料和计算结果后就直接回答，不要重复调用同一个工具。\n"
    "8. 回答简短，用中文，不要编造数字。"
)


# ---------------- 工具实现 ----------------

_CALC_OK = re.compile(r"^[0-9+\-*/%.() ]+$")
MAX_EXPR_CHARS = 60      # 业务算式不可能很长，长的一定有问题
MAX_RESULT = 1e12        # 结果超过一万亿，基本可以断定算歪了


class ToolBox:
    """三个工具 + 记录「摸过哪些块」，摸过的块就是出处的候选。"""

    def __init__(self, retriever=None):
        self.retriever = retriever or rag_lite.Retriever()
        self.touched = []                 # [{file, section, text, score}]
        self.empty_streak = 0             # 连续几次检索零命中，用来判断「是不是压根没有」
        self.calc_used = 0                # calc 已用次数，防止把算数当草稿纸
        self.last_top = None              # 上次检索的 top1，用来判断「有没有查出新东西」
        self.same_top_streak = 0

    # 工具一：检索
    def search_policy(self, query, top_k=SEARCH_TOP_K):
        hits = self.retriever.search(str(query), top_k=top_k)
        if not hits:
            self.empty_streak += 1
            if self.empty_streak >= 3:
                # 小模型会一直换错别字重试（公司超越/公司趁日/公司趈防），
                # 与其让它烧完步数，不如明确告诉它该收手了。
                return ("连续 3 次检索都没有任何命中。资料库里很可能本来就没有这个内容，"
                        "请直接回答「资料中未提及」，不要再换说法重试。")
            return f"检索「{query}」没有任何命中。换一种说法再试，最多再试 {3 - self.empty_streak} 次。"
        self.empty_streak = 0

        # 换了说法但查出来还是同一块 → 等于没查到新东西。
        # 这比「参数完全一样」灵敏得多：3B 很少原样重复，它爱微调措辞。
        top = (hits[0]["file"], hits[0]["section"])
        self.same_top_streak = self.same_top_streak + 1 if top == self.last_top else 0
        self.last_top = top

        for h in hits:
            self._remember(h)
        lines = [f"检索「{query}」找到 {len(hits)} 段："]
        for i, h in enumerate(hits, 1):
            lines.append(f"[{i}] {h['file']} · {h['section']}\n{h['text']}")
        return _cut("\n\n".join(lines))

    # 工具二：精读
    def read_document(self, file, section=""):
        file = str(file).strip()
        section = str(section or "").strip()
        same = [c for c in self.retriever.chunks if c["file"] == file]
        if not same:
            names = sorted({c["file"] for c in self.retriever.chunks})
            return f"没有叫「{file}」的文档。现有文档：{('、'.join(names[:12]))} 等 {len(names)} 份。"

        if not section:                   # 只给文件名 → 列出小节，让模型自己挑
            secs = "\n".join(f"- {c['section']}" for c in same)
            return _cut(f"{file} 共 {len(same)} 节：\n{secs}\n要读哪一节请再调用一次并带上 section。")

        picked = [c for c in same if section in c["section"] or c["section"] in section]
        if not picked:
            secs = "\n".join(f"- {c['section']}" for c in same)
            return _cut(f"{file} 里没有含「{section}」的小节。现有小节：\n{secs}")
        body = "\n\n".join(f"{c['section']}\n{c['text']}" for c in picked)
        for c in picked:
            self._remember(c)
        return _cut(body)

    # 工具三：算数
    def calc(self, expression):
        expr = str(expression).strip()
        if self.calc_used >= CALC_BUDGET:
            # 3B 会把 calc 当草稿纸：算出 2400 之后又写 2400*4，越滚越远。
            # 给个调用预算，超了就逼它用已有结果作答。
            return "算数已经做过两次了，不要再算，请直接用上面算出的数字作答。"
        if not _CALC_OK.match(expr):
            return "只能算数字和 + - * / % ( )，别的字符不行。"
        if len(expr) > MAX_EXPR_CHARS:
            return "算式太长了，只算简单的四则运算。"
        if "**" in expr:
            # 字符集放行了 **（因为 * 在），但业务上不需要幂运算，
            # 而 9**999999 会让 eval 去算一个几十万位的整数。
            return "不支持幂运算，只算 + - * / %。"
        if not any(op in expr for op in "+-*/%"):
            # 没有运算符就没有可算的。3B 常把中间结果再丢回来算一遍，
            # 然后把这个数当新线索继续乘，越算越歪，这里直接掐掉。
            return f"{expr} 是一个已知数字，不需要计算，直接用它作答即可。"
        try:
            val = eval(expr, {"__builtins__": {}}, {})      # 已用白名单正则限定字符
        except Exception as e:
            return f"算式算不出来：{type(e).__name__}"
        if isinstance(val, (int, float)) and abs(val) > MAX_RESULT:
            return "结果太大了，不像正常的业务数字，请检查算式。"
        self.calc_used += 1
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return f"{expr} = {val}"

    # 统一入口：按名字分发，异常不抛出，改成字符串喂回模型，让它自己纠
    def call(self, name, args):
        fn = {"search_policy": self.search_policy,
              "read_document": self.read_document,
              "calc": self.calc}.get(name)
        if fn is None:
            return f"没有叫 {name} 的工具。可用的是 search_policy、read_document、calc。"
        try:
            return fn(**args)
        except TypeError as e:
            return f"调用 {name} 的参数不对：{e}"

    def reset(self):
        """清掉「这一轮问答」的计数，保留 touched（已经摸过的块还能当出处候选）。

        为什么需要它：这三组计数（empty_streak / calc_used / same_top_streak）
        描述的是「一次提问过程」，而 ToolBox 的生命周期比一次提问长。
        本地 CLI 每题新建一个 box 没问题，但 MCP 服务是长驻进程——不清理的话，
        calc 用满两次之后，那个进程里后续所有问题都再也算不了数。
        """
        self.empty_streak = 0
        self.calc_used = 0
        self.last_top = None
        self.same_top_streak = 0

    def _remember(self, chunk):
        if not any(c["file"] == chunk["file"] and c["section"] == chunk["section"]
                   for c in self.touched):
            self.touched.append({"file": chunk["file"], "section": chunk["section"],
                                 "text": chunk["text"], "score": chunk.get("score", 0)})


def _cut(text):
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "……（已截断）"


# ---------------- 主循环 ----------------

def answer(question, retriever=None, max_steps=MAX_STEPS, verbose=False,
           box=None, tools_schema=None):
    """跑一次完整的工具调用循环。

    返回结构和 rag_lite.answer 对齐（answer / sources / refused / reason），
    另外多两个字段：
        steps      每一步调了哪个工具、传了什么、拿到什么（排查用）
        tool_calls 调过的工具名列表（评测算指标用）

    box / tools_schema 是留给「工具从别处来」的注入点：
    默认用本地 ToolBox 和手写 TOOLS；传了 MCPToolBox 就走 MCP。
    循环本身完全不知道工具实现在本地还是另一个进程里——这是接 MCP 的意义。
    """
    from litellm import completion
    from litellm.exceptions import Timeout as LLMTimeout

    tools_schema = TOOLS if tools_schema is None else tools_schema

    def chat(msgs, use_tools=True):
        """调模型。偶发的 500（ollama runner 抽风）重试一次，别把基础设施抖动算成答错。"""
        for attempt in range(2):
            try:
                return completion(model=MODEL, api_key=API_KEY, base_url=BASE_URL,
                                  messages=msgs, temperature=0.2, timeout=120,
                                  **({"tools": tools_schema} if use_tools else {}))
            except LLMTimeout:
                raise
            except Exception:
                if attempt:      # 第二次还失败就把异常抛出去
                    raise
        raise RuntimeError("unreachable")

    box = box if box is not None else ToolBox(retriever)
    if hasattr(box, "reset"):
        box.reset()          # 复用同一个 box（MCP 服务、agent_mcp demo）时，按题清计数
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    steps, called = [], []
    seen = set()          # (工具名, 参数) 去重：小模型很容易把同一个调用重复三遍
    text = ""
    stalled = False
    stop = ""             # 怎么停下来的，评测里用来算「收敛率」

    for step in range(max_steps):
        try:
            resp = chat(messages)
        except LLMTimeout:
            return _fail("模型超时", steps, called)

        msg = resp.choices[0].message
        calls = getattr(msg, "tool_calls", None)

        if not calls:                       # 模型不再调工具 = 认为可以答了
            text = (msg.content or "").strip()
            stop = "模型自己停"
            break

        # 把这次的工具调用原样回填进对话，模型才知道自己调过什么
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name,
                                         "arguments": c.function.arguments or "{}"}}
                           for c in calls],
        })

        keys = [(c.function.name, (c.function.arguments or "").strip()) for c in calls]
        seen_before = set(seen)          # 这一轮执行前的快照，用来判断是不是整轮都在重复

        for c in calls:
            name = c.function.name
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            called.append(name)

            # 重复调用不执行，直接把结果换成一句提醒，省一步也避免绕圈
            key = (name, (c.function.arguments or "").strip())
            if key in seen:
                result = "这个调用你刚刚已经做过了，结果就在上文。请基于已有结果直接回答；要换条件就改参数。"
            else:
                seen.add(key)
                result = box.call(name, args)

            steps.append({"step": step, "tool": name, "args": args, "result": result})
            if verbose:
                print(f"  step{step} {name}({args}) → {result[:80]}…", file=sys.stderr)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})

        # 这一轮调的全是之前调过的东西 → 模型已经查不出新东西了，直接收口。
        # 不这么判的话，3B 会一直重复调用直到撞上 max_steps，白烧十几秒。
        # 这一轮没查到任何新东西 → 再转下去也是白烧时间，直接收口。
        # 两种情况：整轮参数都和之前重复，或者连查几次 top1 都是同一块。
        if (all(k in seen_before for k in keys)
                or getattr(box, "same_top_streak", 0) >= 2):
            stalled = True
            break

        # 3B 不会自己判断「查够了」，得把剩余额度明说，否则它一路调到底。
        left = max_steps - step - 1
        if left == 1:
            messages.append({"role": "user",
                             "content": "（只剩 1 次工具调用机会，如果上面的资料已经够了，请直接作答。）"})
        elif left == 0:
            messages.append({"role": "user", "content": "（工具调用机会已用完，请直接作答。）"})

    if not text:
        # 收口：把 tools 整个去掉，逼模型用已有资料作答。
        # 注意不能用 tool_choice="none"，ollama 不认这个参数。
        why = "没有查出新信息" if stalled else f"走满 {max_steps} 步"
        stop = why + "后收口"
        try:
            resp = chat(messages + [{"role": "user",
                                     "content": "请基于上面已经查到的资料直接回答，不要再调用工具。"}],
                        use_tools=False)
            text = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            return _fail(f"{why}仍未收敛，且收口调用失败：{type(e).__name__}", steps, called)

    # 一个工具都没查就想答 → 不采信（这条规则挡的是「凭记忆编」）
    if not called:
        return _fail("模型没有调用任何工具就想直接回答", steps, called)

    if not text:
        return _fail("模型没有给出回答", steps, called)

    # 拒答闸：和单轮链路用同一条规则，别在两个地方各写一份（以前这里写的是
    # `"未提及" in text`，答案里带这三个字就会被整条丢掉）
    if rag_lite.says_not_found(text):
        return {"answer": rag_lite.REFUSAL, "sources": [], "hits": box.touched,
                "refused": True, "reason": "模型判定资料不足", "stop": stop,
                "steps": steps, "tool_calls": called}

    # 出处：只在「这次真的摸过的块」里做词面回填，比全库回填更准
    sources = [{"file": h["file"], "section": h["section"], "score": h["score"]}
               for h in rag_lite.attribute_sources(text, box.touched)]
    return {"answer": text, "sources": sources, "hits": box.touched,
            "refused": False, "reason": "", "stop": stop,
            "steps": steps, "tool_calls": called}


def _fail(reason, steps, called):
    """没答出来（超时、没调工具、收口失败）。

    注意 error=True：这和「资料里没有、主动拒答」是两回事。
    不加这个标记的话，评测会把「模型超时」当成「谨慎拒答」，
    负样本白拿分、误拒率也被算错——指标会替系统撒谎。
    """
    return {"answer": f"（没能完成）{reason}", "sources": [], "hits": [],
            "refused": True, "reason": reason, "stop": "异常退出",
            "error": True, "steps": steps, "tool_calls": called}


# ---------------- 手工试用 ----------------

DEMO = [
    "出差 4 天，餐费补贴一共多少",
    "去一线城市出差住 4 晚，住宿费最多能报多少",
    "食堂几点开饭",
    "我工龄 12 年了，年假有几天",
    "公司股价多少",
]

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    r = rag_lite.Retriever()
    qs = sys.argv[1:] or DEMO
    for q in qs:
        print(f"\n{'=' * 60}\n问：{q}")
        res = answer(q, retriever=r, verbose=True)
        print(f"答：{res['answer']}")
        print(f"工具：{res['tool_calls'] or '（没调）'}  | 拒答：{res['refused']}  | {res['reason']}")
        for s in res["sources"]:
            print(f"  出处：{s['file']} · {s['section']}")
