"""工具调用循环：收敛、熔断、收口、重试。

这一组是整个项目里唯一"必须用假模型才能测"的地方。
真模型不会配合你连续 5 次调同一个工具，所以这些分支在 evals 里永远摸不到；
但真上线出问题时，坏的就是这些分支。
"""

import pytest

import agent
from conftest import reply, tool_call


class FakeTimeout(Exception):
    """替身版的 litellm Timeout，免得为了测一个 except 分支去构造 openai 的异常。"""


@pytest.fixture
def timeouts(monkeypatch):
    import litellm.exceptions as le
    monkeypatch.setattr(le, "Timeout", FakeTimeout)
    return FakeTimeout


def search(query="住宿费上限"):
    return reply(calls=[tool_call("search_policy", query=query)])


class TestHappyPath:
    def test_查一次再答(self, retriever, fake_llm):
        fake_llm.play(search(), reply("一线城市每人每晚 600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is False
        assert r["tool_calls"] == ["search_policy"]
        assert r["stop"] == "模型自己停"
        assert r["sources"], "答出来必须带出处"
        assert "600" in r["answer"]

    def test_查了再算(self, retriever, fake_llm):
        fake_llm.play(
            search("餐费补贴"),
            reply(calls=[tool_call("calc", expression="4*100")]),
            reply("出差 4 天的餐费补贴是 400 元。"),
        )
        r = agent.answer("出差 4 天餐补多少", retriever=retriever)
        assert r["tool_calls"] == ["search_policy", "calc"]
        assert "400" in r["answer"]

    def test_工具结果以tool角色回填(self, retriever, fake_llm):
        fake_llm.play(search(), reply("600 元。"))
        agent.answer("住宿费上限", retriever=retriever)
        last = fake_llm.calls[1]["messages"][-1]
        assert last["role"] == "tool"
        assert last["tool_call_id"]          # 少了这个 id，ollama 会直接 400

    def test_正常轮都带tools参数(self, retriever, fake_llm):
        fake_llm.play(search(), reply("600 元。"))
        agent.answer("住宿费上限", retriever=retriever)
        assert "tools" in fake_llm.calls[0]
        assert fake_llm.calls[0]["tools"] is agent.TOOLS


class TestRefusal:
    def test_一次工具都不调就想答_不采信(self, retriever, fake_llm):
        # 模型凭记忆直接作答，等于绕过了整个检索。必须拦。
        fake_llm.play(reply("每人每晚 800 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is True
        assert "没有调用任何工具" in r["reason"]
        assert r["answer"].startswith("（没能完成）")

    def test_没答出来要带error标记(self, retriever, fake_llm):
        """refused=True 不等于「主动拒答」。

        系统失败（超时、没调工具、收口失败）如果只标 refused，评测会把它们
        算成「谨慎拒答」——负样本白拿分、误拒率也被算错，指标就开始替系统撒谎。
        """
        fake_llm.play(reply("每人每晚 800 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["error"] is True
        assert r["stop"] == "异常退出"

    def test_模型说未提及_统一成标准拒答(self, retriever, fake_llm):
        fake_llm.play(search(), reply("资料中未提及。"))
        r = agent.answer("公司股价多少", retriever=retriever)
        assert r["refused"] is True
        assert r["answer"] == agent.rag_lite.REFUSAL
        assert r["sources"] == []


class TestConvergence:
    def test_重复调用同一工具就收口_不再执行(self, retriever, fake_llm):
        # 这是 3B 最典型的行为：换个措辞反复查同一个东西。
        fake_llm.play(search(), search(), reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["stop"] == "没有查出新信息后收口"
        assert len(r["steps"]) == 2
        assert "已经做过了" in r["steps"][1]["result"], "第二次不该真的执行工具"

    def test_查不出新内容也收口(self, retriever, fake_llm):
        # 话说得不一样，但检索回的 top1 都是同一块 → 等于没查到新东西。
        # 三个说法都指向《差旅报销/一、住宿费上限》，streak 到 2 就收口。
        fake_llm.play(search("住宿费上限"),
                      search("住宿费上限是多少"),
                      search("一线城市住宿费上限"),
                      reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever, max_steps=3)
        assert r["stop"] == "没有查出新信息后收口"
        assert len(r["steps"]) == 3

    def test_撞上限后收口调用不带tools(self, retriever, fake_llm):
        # 不传 tools 是逼模型收口的唯一可行办法：
        # 传 tool_choice="none" 会被 ollama 拒绝（这是踩过的坑，别再改回去）
        fake_llm.play(search("a"), search("b"), reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever, max_steps=2)
        assert r["stop"] == "走满 2 步后收口"
        assert "tools" not in fake_llm.calls[-1], "收口那次必须去掉 tools"
        assert len(fake_llm.calls) == 3

    def test_工具调用次数不超过步数上限(self, retriever, fake_llm):
        fake_llm.play(search("a"), search("b"), search("c"), reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever, max_steps=3)
        assert len(r["steps"]) <= 3
        assert len(fake_llm.calls) <= 4        # 3 次工具轮 + 1 次收口

    def test_剩余额度会写进对话(self, retriever, fake_llm):
        # 3B 不会自己判断"查够了"，得把额度明说
        fake_llm.play(search("a"), search("b"), reply("600 元。"))
        agent.answer("住宿费上限", retriever=retriever, max_steps=2)
        sent = [m["content"] for m in fake_llm.calls[1]["messages"] if m["role"] == "user"]
        assert any("只剩 1 次" in c for c in sent)


class TestResilience:
    def test_模型超时算拒答而不是崩掉(self, retriever, fake_llm, timeouts):
        fake_llm.play(timeouts("模拟超时"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is True
        assert r["reason"] == "模型超时"
        assert r["stop"] == "异常退出"

    def test_偶发500会重试一次(self, retriever, fake_llm):
        # ollama 的 runner 偶尔抽风，重试一次能救回来；
        # 不重试就会把基础设施抖动记成"答错"，污染评测数字
        fake_llm.play(RuntimeError("500"), search(), reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is False
        assert len(fake_llm.calls) == 3

    def test_连续两次500才算失败(self, retriever, fake_llm):
        fake_llm.play(RuntimeError("500"), RuntimeError("500"))
        with pytest.raises(RuntimeError):
            agent.answer("住宿费上限", retriever=retriever)

    def test_收口调用失败不会吞掉已查到的步骤(self, retriever, fake_llm):
        fake_llm.play(search("a"), RuntimeError("down"), RuntimeError("down"))
        r = agent.answer("住宿费上限", retriever=retriever, max_steps=1)
        assert r["refused"] is True
        assert "收口调用失败" in r["reason"]
        assert r["steps"], "失败也要留下轨迹，否则没法排查"


class TestResultShape:
    def test_返回结构和单轮对齐(self, retriever, fake_llm):
        fake_llm.play(search(), reply("600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        for key in ("answer", "sources", "refused", "reason"):
            assert key in r
        # 多出来的两个字段是评测要用的
        assert isinstance(r["steps"], list)
        assert isinstance(r["tool_calls"], list)

    def test_sources里的块都是这次真的摸过的(self, retriever, fake_llm):
        fake_llm.play(search("住宿费上限"), reply("一线城市每人每晚 600 元。"))
        r = agent.answer("住宿费上限", retriever=retriever)
        touched = {(c["file"], c["section"]) for c in r["hits"]}
        for s in r["sources"]:
            assert (s["file"], s["section"]) in touched
