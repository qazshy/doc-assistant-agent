"""MCP 层：服务端暴露了什么、客户端能不能接上、接上之后 agent 还对不对。

分两半：
  - 进程内（Client(mcp_server.mcp)）：验工具清单和 schema，毫秒级
  - 跨进程（MCPToolBox → 起子进程）：验真实 stdio 传输，多花 2 秒

都不调模型，所以整组进 CI 没问题。
"""

import asyncio
import re

import pytest

import agent
import agent_mcp
import mcp_server
from conftest import reply, tool_call


def run(coro):
    """在测试里跑一段 async：pytest 没装 pytest-asyncio，手动兜一层。"""
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def reset_server_state():
    # 服务端的 ToolBox 是模块级单例，calc 预算和熔断计数会跨用例累计。
    # 每个用例开始前清一遍，否则第二个用例会莫名其妙收到"已经做过两次"。
    # 线上不靠这个 fixture，靠 mcp_server._box() 的空闲重置，见 TestIdleReset。
    mcp_server._BOX.calc_used = 0
    mcp_server._BOX.empty_streak = 0
    mcp_server._BOX.same_top_streak = 0
    mcp_server._BOX.last_top = None
    yield


class TestIdleReset:
    """长驻进程里的「一轮对话」边界只能靠空闲时间来近似。"""

    def test_空闲够久就清计数(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(mcp_server.time, "monotonic", lambda: now[0])

        box = mcp_server._box()
        box.calc("1+1")
        box.calc("2+2")
        assert "两次" in box.calc("3+3"), "同一轮里预算该生效"

        now[0] += mcp_server.IDLE_RESET + 1
        again = mcp_server._box()
        assert again.calc_used == 0, "隔了这么久还算同一轮，calc 会永久失效"
        assert again.calc("3+3").endswith("= 6")

    def test_间隔很短不清计数(self, monkeypatch):
        now = [2000.0]
        monkeypatch.setattr(mcp_server.time, "monotonic", lambda: now[0])

        box = mcp_server._box()
        box.calc("1+1")
        box.calc("2+2")

        now[0] += 1.0              # 一次提问过程中的连续工具调用
        assert "两次" in mcp_server._box().calc("3+3")


class TestMCPToolBoxRemember:
    """跨进程只回文本，出处候选得从返回里反解。

    这里不启子进程（用 __new__ 造一个空壳），验的是「格式理解对不对」，
    真实 stdio 那条路由下面的跨进程用例覆盖。
    """

    @staticmethod
    def _bare():
        box = object.__new__(agent_mcp.MCPToolBox)
        box.touched = []
        box.same_top_streak = 0
        return box

    def test_read_document成功回包被记成出处(self):
        box = self._bare()
        box._remember_doc({"file": "员工宿舍.md", "section": "二、住宿标准"},
                          "二、住宿标准\n两人一间，每月收取管理费 300 元。")
        assert box.touched == [{"file": "员工宿舍.md", "section": "二、住宿标准",
                                "text": "两人一间，每月收取管理费 300 元。", "score": 0}]

    def test_只列小节不算读到了(self):
        box = self._bare()
        box._remember_doc({"file": "员工宿舍.md"},
                          "员工宿舍.md 共 3 节：\n- 一、申请条件\n- 二、住宿标准\n"
                          "要读哪一节请再调用一次并带上 section。")
        assert box.touched == []

    def test_找不到文件或小节都不算(self):
        box = self._bare()
        box._remember_doc({"file": "不存在.md"}, "没有叫「不存在.md」的文档。现有文档：…")
        box._remember_doc({"file": "员工宿舍.md", "section": "九"},
                          "员工宿舍.md 里没有含「九」的小节。\n现有小节：- 一、申请条件")
        assert box.touched == []

    def test_reset清掉上一题的出处(self):
        box = self._bare()
        box._remember_doc({"file": "a.md", "section": "一"}, "一\n正文")
        box.same_top_streak = 2
        box.reset()
        assert box.touched == [], "上一题摸过的块会串到这一题的出处里"
        assert box.same_top_streak == 0


class TestServerSurface:
    """服务端对外暴露了什么——这是 MCP 的"接口契约"，改了就影响所有客户端。"""

    def test_暴露三个工具(self):
        tools = run(self._list())
        assert {t.name for t in tools} == {"search_policy", "read_document", "calc"}

    def test_每个工具都有描述(self):
        # 描述会被客户端拿去喂模型，空的等于让模型猜这个工具干嘛
        for t in run(self._list()):
            assert t.description and len(t.description) > 10, f"{t.name} 缺描述"

    def test_schema从类型标注生成(self):
        by_name = {t.name: t for t in run(self._list())}
        sp = _schema(by_name["search_policy"])
        assert sp["required"] == ["query"]
        assert sp["properties"]["query"]["type"] == "string"

        rd = _schema(by_name["read_document"])
        assert rd["required"] == ["file"]                 # section 有默认值，不强制
        assert rd["properties"]["section"]["default"] == ""

    def test_参数说明来自docstring(self):
        # 这是 MCP 比手写 schema 省事的地方，也是它的代价：
        # 想调描述词就得来服务端改 docstring，客户端没法覆盖
        sp = _schema({t.name: t for t in run(self._list())}["search_policy"])
        assert "住宿费上限" in sp["properties"]["query"]["description"]

    async def _list(self):
        from fastmcp import Client
        async with Client(mcp_server.mcp) as c:
            return await c.list_tools()


def _schema(tool):
    # MCP SDK v2 把 inputSchema 改名成 input_schema
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


@pytest.fixture(scope="module")
def mcp_box():
    """整个模块共用一个子进程：起一次要 2 秒，每个用例起一次太浪费。"""
    from agent_mcp import MCPToolBox
    box = MCPToolBox(timeout=120)
    yield box
    box.close()


class TestProtocolCall:
    """真走一遍协议：initialize → tools/call → 拿回内容。"""

    def test_算数工具(self):
        out = run(self._call("calc", {"expression": "4*100"}))
        assert out == "4*100 = 400"

    def test_检索工具(self):
        out = run(self._call("search_policy", {"query": "住宿费上限"}))
        assert "差旅报销.md" in out
        assert "一、住宿费上限" in out

    def test_精读工具(self):
        out = run(self._call("read_document", {"file": "差旅报销.md"}))
        assert "一、住宿费上限" in out

    def test_不存在的工具会报错(self):
        with pytest.raises(Exception):
            run(self._call("delete_everything", {}))

    async def _call(self, name, args):
        from fastmcp import Client
        async with Client(mcp_server.mcp) as c:
            res = await c.call_tool(name, args)
            return "\n".join(getattr(b, "text", "") for b in (res.content or []))


class TestClientSide:
    """跨进程：agent 侧真的起一个子进程连上去。"""

    def test_连上子进程并拿到同样的三个工具(self, mcp_box):
        names = [t["function"]["name"] for t in mcp_box.tools]
        assert names == ["search_policy", "read_document", "calc"]

    def test_schema翻译成openai格式(self, mcp_box):
        for t in mcp_box.tools:
            assert t["type"] == "function"
            assert set(t["function"]) == {"name", "description", "parameters"}

    def test_调用能拿到文本(self, mcp_box):
        assert mcp_box.call("calc", {"expression": "5*450+5*100"}) == "5*450+5*100 = 2750"

    def test_出处能从返回文本里反解出来(self, mcp_box):
        mcp_box.touched.clear()
        mcp_box.call("search_policy", {"query": "住宿费上限"})
        assert mcp_box.touched, "没反解出任何候选，出处就永远为空"
        hit = mcp_box.touched[0]
        assert hit["file"] == "差旅报销.md"
        assert hit["section"] == "一、住宿费上限"
        assert "600" in hit["text"], "正文没捞回来，attribute_sources 就没法比字"

    def test_工具异常变成字符串而不是抛出去(self, mcp_box):
        out = mcp_box.call("不存在的工具", {})
        assert "失败" in out


class TestAgentOverMCP:
    """最关键的一条：循环完全不知道工具在别的进程里。"""

    def test_用MCP工具跑完一轮(self, mcp_box, fake_llm):
        mcp_box.touched.clear()
        fake_llm.play(
            reply(calls=[tool_call("search_policy", query="住宿费上限")]),
            reply("一线城市每人每晚 600 元。"),
        )
        r = agent.answer("住宿费上限", box=mcp_box, tools_schema=mcp_box.tools)
        assert r["refused"] is False
        assert r["tool_calls"] == ["search_policy"]
        assert "600" in r["answer"]
        assert r["sources"], "跨进程也要能标出处"
        assert r["sources"][0]["file"] == "差旅报销.md"

    def test_发出去的schema就是服务端给的(self, mcp_box, fake_llm):
        fake_llm.play(reply("不查了"))
        agent.answer("随便问问", box=mcp_box, tools_schema=mcp_box.tools)
        sent = fake_llm.calls[0]["tools"]
        assert [t["function"]["name"] for t in sent] == \
               [t["function"]["name"] for t in mcp_box.tools]
