r"""把 agent 的模型换成「工具从 MCP 来」，验证循环和工具实现可以解耦。

对比一下两种接法：

    agent.py      工具直接 in-process 调用 ToolBox，schema 是手写的 TOOLS
    agent_mcp.py  工具跑在另一个进程里（mcp_server.py），schema 由服务端下发

业务代码一行没改：agent.answer 只认「一个能 .call(name, args) 的东西」和
「一份 OpenAI 格式的 schema」，不管工具在哪。

跑法：
    .\.venv\Scripts\python.exe agent_mcp.py                     # 跑几条示意问题
    .\.venv\Scripts\python.exe agent_mcp.py "出差4天餐补一共多少"

这里有两个 MCP 特有的坑，代码里都处理了，面试被问「MCP 有什么代价」可以直接讲：

1. **schema 是服务端给的**，不能手调。本地那版 TOOLS 里的描述是逐字打磨过、
   专门喂 3B 的；走 MCP 后描述来自 mcp_server 的 docstring，改字得去服务端改。
2. **工具结果只有文本**。本地 ToolBox 能直接拿到 hits 对象算出处；
   跨进程只回来一段字符串，出处候选得从 "[1] 文件 · 小节" 这种格式里反解。
   这就是为什么下面有 _TOUCHED_RE —— 不是懒，是协议边界。
"""

import asyncio
import json
import re
import sys
import threading
from pathlib import Path

import agent

HERE = Path(__file__).resolve().parent
SERVER = HERE / "mcp_server.py"

# 从工具返回的文本里反解出处候选，配合 mcp_server 里 search_policy 的固定格式：
#     [1] 差旅报销.md · 一、住宿费上限
#     住宿费按出差目的地城市分级……（这块的正文）
# 标题和正文都要捞回来：只留文件名和小节的话，attribute_sources 没有正文可比字，
# 覆盖率永远是 0，出处会退化成"永远报第一块"。
_HEADER_RE = re.compile(r"^\[(\d+)\]\s*(.+?)\s*·\s*(.+)$", re.MULTILINE)


class MCPToolBox:
    """把 MCP 客户端包成本地 ToolBox 的样子（.call / .touched）。

    为什么要这么绕：fastmcp 的 Client 是 async 的，而 agent.answer 和整个
    评测脚本都是同步的。与其把整条链路改成 async，不如在这里开一个后台
    事件循环线程，把 async 调用同步化——边界只有这一个类，脏活集中。
    """

    def __init__(self, transport=None, timeout=180):
        from fastmcp import Client
        from fastmcp.client.transports import PythonStdioTransport

        self.timeout = timeout
        self.touched = []            # [{file, section, text, score}]，用来算出处
        self.same_top_streak = 0     # 假装有本地那套熔断状态（MCP 侧无状态）

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        self._client = Client(transport or PythonStdioTransport(str(SERVER)))
        self._call_async(self._client.__aenter__())
        self.tools = self._fetch_tools()
        print(f"[MCP] 已连上 {SERVER.name}，{len(self.tools)} 个工具："
              f"{[t['function']['name'] for t in self.tools]}", file=sys.stderr)

    # ---- 同步化外壳 ----

    def _call_async(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout)

    # ---- 握手：把 MCP 的工具体翻译成 OpenAI tools 格式 ----

    def _fetch_tools(self):
        listed = self._call_async(self._client.list_tools())
        out = []
        for t in listed:
            # MCP SDK v2 把 inputSchema 改名成 input_schema，两个都试一下
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
            out.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": schema,
                },
            })
        return out

    # ---- 调用 ----

    def call(self, name, args):
        try:
            result = self._call_async(self._client.call_tool(name, args))
        except Exception as e:
            # agent.answer 约定：工具异常不抛出，变成字符串喂回模型让它自己纠
            return f"调用 {name} 失败：{type(e).__name__}: {e}"

        text = "\n".join(getattr(b, "text", "") for b in (result.content or []))
        text = text or "(工具没有返回内容)"
        if name == "search_policy":
            self._remember(text)
        elif name == "read_document":
            self._remember_doc(args or {}, text)
        return text

    def _remember(self, text):
        """从检索结果文本里捞回 {文件, 小节, 正文}，当成出处候选。"""
        heads = list(_HEADER_RE.finditer(text))
        for i, m in enumerate(heads):
            file, section = m.group(2).strip(), m.group(3).strip()
            body_start = m.end()
            body_end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            body = text[body_start:body_end].strip()
            self._add(file, section, body)

    def _remember_doc(self, args, text):
        """read_document 的返回没有文件头，只能按「小节名\\n正文」的格式和参数还原。

        不补这一步的话，靠「读原文」答出来的题，出处候选里一块都没有，
        attribute_sources 只能退回到别的检索块上——t11 那类题会因此标错出处。
        """
        file = str(args.get("file") or "").strip()
        if not file or not text:
            return
        # 这三种回包都是「没读到」，不该记成出处
        if "没有叫" in text or "里没有含" in text or "要读哪一节" in text:
            return
        first, _, rest = text.partition("\n")
        section = first.strip() or str(args.get("section") or "").strip()
        self._add(file, section, rest.strip())

    def _add(self, file, section, body):
        if not section:
            return
        if not any(c["file"] == file and c["section"] == section for c in self.touched):
            self.touched.append({"file": file, "section": section,
                                 "text": body, "score": 0})

    def reset(self):
        """每一题开始前清空：跨进程只回文本，上一题的块留着会串到这一题的出处里。"""
        self.touched.clear()
        self.same_top_streak = 0

    # ---- 生命周期 ----

    def close(self):
        try:
            self._call_async(self._client.__aexit__(None, None, None))
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def answer(question, max_steps=agent.MAX_STEPS, verbose=False):
    """和 agent.answer 同样是「一问一答」，区别只在工具从 MCP 来。"""
    with MCPToolBox() as box:
        return agent.answer(question, box=box, tools_schema=box.tools,
                            max_steps=max_steps, verbose=verbose)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")

    qs = sys.argv[1:] or [
        "出差 4 天，餐费补贴一共多少",
        "食堂几点开饭",
    ]
    with MCPToolBox() as box:
        print("\n工具 schema（由服务端下发，不是本地手写的）：")
        print(json.dumps(box.tools, ensure_ascii=False, indent=2)[:600] + " …")
        for q in qs:
            print(f"\n{'=' * 60}\n问：{q}")
            r = agent.answer(q, box=box, tools_schema=box.tools, verbose=True)
            print(f"答：{r['answer']}")
            print(f"工具：{r['tool_calls']}  | 拒答：{r['refused']}")
            for s in r["sources"]:
                print(f"  出处：{s['file']} · {s['section']}")
