"""两道闸：什么时候该拒答、什么时候该进模型。

这些用例全部用假模型，所以能断言「模型到底被调了几次」——
第一道闸的全部价值就是「不该答的时候一次都别调」，这个在 eval 里看不出来。
"""

from conftest import reply

import rag_lite


class TestGateOne:
    def test_零命中直接拒答_不调模型(self, stub_retriever, fake_llm):
        r = rag_lite.answer("公司股价多少", retriever=stub_retriever([]))
        assert r["refused"] is True
        assert r["answer"] == rag_lite.REFUSAL
        assert r["sources"] == []
        assert fake_llm.calls == [], "零命中还去调模型，白烧一次调用"

    def test_分数低于阈值直接拒答_不调模型(self, stub_retriever, fake_llm):
        low = stub_retriever([{"file": "a.md", "section": "一", "text": "x", "score": 0.4}])
        r = rag_lite.answer("随便问问", retriever=low)
        assert r["refused"] is True
        assert str(rag_lite.MIN_SCORE) in r["reason"]
        assert fake_llm.calls == []

    def test_分数刚好等于阈值会放行(self, stub_retriever, fake_llm):
        edge = stub_retriever([{"file": "a.md", "section": "一",
                                "text": "一线城市 600 元",
                                "score": rag_lite.MIN_SCORE}])
        fake_llm.play(reply("600 元"))
        r = rag_lite.answer("住宿多少", retriever=edge)
        assert r["refused"] is False
        assert len(fake_llm.calls) == 1


class TestGateTwo:
    def test_模型说未提及_统一成标准拒答(self, retriever, fake_llm):
        fake_llm.play(reply("资料中未提及。"))
        r = rag_lite.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is True
        assert r["answer"] == rag_lite.REFUSAL
        assert r["sources"] == [], "拒答时不该带出处"
        assert r["hits"], "拒答也要保留 hits，方便分辨是检索问题还是模型问题"

    def test_模型措辞不同也能识别(self, retriever, fake_llm):
        fake_llm.play(reply("这份资料未提及相关内容。"))
        assert rag_lite.answer("住宿费上限", retriever=retriever)["refused"] is True

    def test_正常回答一定带出处(self, retriever, fake_llm):
        fake_llm.play(reply("一线城市每人每晚 600 元。"))
        r = rag_lite.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is False
        assert r["sources"], "答出来了就必须有出处"
        assert r["sources"][0]["file"] == "差旅报销.md"

    def test_长答案里出现未提及_不算拒答(self, retriever, fake_llm):
        """回归：以前闸二写的是 `"未提及" in text`，答案里带这三个字就被整条丢掉。

        3B 很爱在正确答案末尾补一句「其余情况资料未提及」，那种回答是对的，
        只是句子里恰好有这三个字。按子串判断会把答对的题变成误拒。
        """
        fake_llm.play(reply("一线城市每人每晚 600 元；二三线城市标准资料未提及，请询问行政。"))
        r = rag_lite.answer("住宿费上限", retriever=retriever)
        assert r["refused"] is False, "答案里出现「未提及」不等于它拒答了"
        assert "600" in r["answer"]


class TestRefusalDetector:
    """闸二到底认哪些回答是拒答。"""

    def test_标准拒答句(self):
        assert rag_lite.says_not_found("资料中未提及。") is True

    def test_很短的未提及也算(self):
        assert rag_lite.says_not_found("未提及") is True

    def test_带前言的短拒答也算(self):
        assert rag_lite.says_not_found("这份资料未提及相关内容。") is True

    def test_长答案里的未提及不算(self):
        assert rag_lite.says_not_found("住宿 600 元，二线城市标准未提及，请询问行政。") is False

    def test_空回答不算拒答(self):
        # 空回答是「没答出来」，不该被当成「资料里没有」——那是两种事故
        assert rag_lite.says_not_found("   ") is False


class TestPrompt:
    def test_prompt带上了命中的原文和问题(self, stub_retriever, fake_llm):
        fake_llm.play(reply("600 元"))
        rag_lite.answer("住宿多少", retriever=stub_retriever([
            {"file": "差旅报销.md", "section": "一、住宿费上限",
             "text": "一线城市 600 元。", "score": 6.0}]))
        sent = fake_llm.calls[0]["messages"]
        assert sent[0]["role"] == "system"
        assert "差旅报销.md" in sent[1]["content"]
        assert "住宿多少" in sent[1]["content"]

    def test_禁用资料外的知识写进了system(self):
        prompt = rag_lite.build_prompt(
            "问题", [{"file": "a.md", "section": "一", "text": "正文"}])
        assert "禁止使用资料以外的知识" in prompt[0]["content"]
        assert "资料中未提及" in prompt[0]["content"]

    def test_温度是0点2_结果可复现(self, retriever, fake_llm):
        fake_llm.play(reply("600 元"))
        rag_lite.answer("住宿费上限", retriever=retriever)
        assert fake_llm.calls[0]["temperature"] == 0.2
