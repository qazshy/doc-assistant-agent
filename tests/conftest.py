"""pytest 共享装置。

这里只回答一件事：**怎么在不启动 ollama 的情况下把模型换掉。**

做法是 monkeypatch `litellm.completion`。两个模块都是在函数内部
`from litellm import completion`，所以调用时会去 litellm 模块上现取属性，
patch 模块属性就能同时掐住 rag_lite 和 agent，不用改被测代码。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # 让 tests 能 import rag_lite / agent / web_server


def reply(content="", calls=None):
    """造一个 litellm 风格的响应：choices[0].message.{content, tool_calls}。"""
    tool_calls = None
    if calls:
        tool_calls = [
            SimpleNamespace(id=f"call_{i}", type="function",
                            function=SimpleNamespace(name=name, arguments=arguments))
            for i, (name, arguments) in enumerate(calls)
        ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))]
    )


def tool_call(name, **args):
    """按 OpenAI tools 协议的写法造一条工具调用，参数是 JSON 字符串。"""
    import json
    return (name, json.dumps(args, ensure_ascii=False))


class FakeLLM:
    """按剧本返回的假模型。

    用法：
        fake_llm.play(reply(calls=[tool_call("search_policy", query="住宿费上限")]),
                      reply("每人每晚 600 元"))
        agent.answer("住宿能报多少")

    剧本用完还要调模型 → 直接抛 AssertionError，这样「多调了一次」会变成
    一条明确的测试失败，而不是一个悄悄变慢的用例。
    """

    def __init__(self):
        self.script = []
        self.calls = []            # 每次调模型的入参，用来断言 messages / tools

    def play(self, *responses):
        self.script = list(responses)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError(
                f"假模型的剧本用完了，但代码又调了一次模型（第 {len(self.calls)} 次）")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def fake_llm(monkeypatch):
    """把模型换掉。所有不需要真模型的测试都应该用这个。"""
    import litellm
    fake = FakeLLM()
    monkeypatch.setattr(litellm, "completion", fake)
    return fake


@pytest.fixture(scope="session")
def retriever():
    """整个测试会话只建一次索引（读 52 份 md + 算 BM25，约 0.1 秒）。"""
    import rag_lite
    return rag_lite.Retriever()


@pytest.fixture
def box(retriever):
    """每个用例一个干净的 ToolBox，避免 empty_streak / calc_used 串场。"""
    import agent
    return agent.ToolBox(retriever)


class StubRetriever:
    """手工指定命中块的检索器，用来隔离「检索」这一步，专测下游逻辑。"""

    def __init__(self, hits):
        self.hits = hits
        self.chunks = hits                 # read_document 会遍历 chunks
        self.queries = []

    def search(self, query, top_k=3):
        self.queries.append(query)
        return self.hits[:top_k]


def chunk(file="差旅报销.md", section="一、住宿费上限", text="一线城市 600 元。", score=6.0):
    return {"file": file, "section": section, "text": text, "score": score}


@pytest.fixture
def stub_retriever():
    return StubRetriever
