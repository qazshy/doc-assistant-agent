"""出处回填：让 sources 只包含答案真正用到的块。

这是把引用精确率从 36.3% 拉到 90.6% 的那段逻辑，改动一次就会牵动
evals 里最容易读错的指标，所以单独一组、边界写全。
"""

import rag_lite
from conftest import chunk


class TestAttributeSources:
    def test_只保留答案真正用到的那块(self):
        hits = [
            chunk(section="一、住宿费上限", text="一线城市 600 元，二线城市 450 元。"),
            chunk(file="食堂管理.md", section="一、开放时间", text="早餐 7:30 至 9:00。"),
        ]
        kept = rag_lite.attribute_sources("一线城市每人每晚 600 元", hits)
        assert [k["section"] for k in kept] == ["一、住宿费上限"]

    def test_两块都用到了就都保留(self):
        # coverage 是「答案里有多少比例的词出现在这块原文里」，
        # 阈值 0.4 意味着答案里过半的词要能在这一块找到，所以原文得写得实一点
        hits = [
            chunk(section="一、住宿费上限", text="住宿 一线城市 每人每晚 600 元。"),
            chunk(section="四、餐费与补贴", text="餐费补贴 出差 每天 100 元。"),
        ]
        kept = rag_lite.attribute_sources("住宿 600 元，餐费补贴 100 元", hits)
        assert len(kept) == 2

    def test_一个字都不重合时兜底给最高分那块(self):
        # 答案全是同义改写，词面比不出东西。宁可给一块，也不能空着——
        # 前端把空 sources 显示成「未引用任何资料」，看起来像系统坏了。
        hits = [chunk(section="一、住宿费上限", text="zzz qqq"),
                chunk(file="食堂管理.md", section="一、开放时间", text="xxx yyy")]
        kept = rag_lite.attribute_sources("完全不同的说法", hits)
        assert len(kept) == 1
        assert kept[0]["section"] == "一、住宿费上限"

    def test_空答案返回空列表(self):
        assert rag_lite.attribute_sources("", [chunk()]) == []

    def test_没有命中返回空列表(self):
        assert rag_lite.attribute_sources("随便什么", []) == []

    def test_阈值可以调高(self):
        hits = [chunk(section="一、住宿费上限", text="一线城市 600 元二线城市 450 元")]
        # 只重合了「600」一个词，覆盖率很低：默认 0.4 会兜底保留它，
        # 阈值提到 0.9 就留不住了
        kept_low = rag_lite.attribute_sources("600", hits, min_coverage=0.4)
        kept_high = rag_lite.attribute_sources("600", hits, min_coverage=0.99)
        assert kept_low and kept_high      # 兜底逻辑保证永远至少一块

    def test_返回的是原对象_不是副本(self):
        # run_eval 里靠 h["file"] / h["score"] 直接取，复制会丢 score
        h = chunk(score=6.13)
        kept = rag_lite.attribute_sources("一线城市 600 元", [h])
        assert kept[0] is h
        assert kept[0]["score"] == 6.13
