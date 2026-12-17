"""检索层：切块、打分、排序。

这里不调模型，所以结果完全确定，断言可以写死。
"""

from collections import Counter

import rag_lite


class TestChunks:
    def test_语料非空(self, retriever):
        assert len(retriever.chunks) > 100
        assert len({c["file"] for c in retriever.chunks}) >= 50

    def test_每块字段齐全(self, retriever):
        for c in retriever.chunks:
            assert c["file"].endswith(".md")
            assert c["section"].strip(), f"{c['file']} 有块缺小节名"
            assert c["text"].strip(), f"{c['file']}/{c['section']} 是空块"

    def test_同一个文件内小节不重复(self, retriever):
        by_file = {}
        for c in retriever.chunks:
            by_file.setdefault(c["file"], []).append(c["section"])
        for f, secs in by_file.items():
            assert len(secs) == len(set(secs)), f"{f} 有重复小节，切块逻辑坏了"

    def test_一级标题不进正文(self, retriever):
        # "# 差旅报销制度" 这种一级标题只是文档名，不该混进任何块
        for c in retriever.chunks:
            assert not c["text"].startswith("# "), f"{c['file']}/{c['section']} 混进了一级标题"


class TestSearch:
    def test_直白的问法能命中正确的小节(self, retriever):
        hits = retriever.search("住宿费上限", top_k=3)
        assert hits, "零命中说明索引或分词坏了"
        assert hits[0]["file"] == "差旅报销.md"
        assert hits[0]["section"] == "一、住宿费上限"

    def test_命中结果按分数降序(self, retriever):
        scores = [h["score"] for h in retriever.search("年休假", top_k=5)]
        assert scores == sorted(scores, reverse=True)

    def test_只返回有命中的块(self, retriever):
        # 分数为 0 的块没有任何词重合，塞给模型只是噪声
        for h in retriever.search("年休假", top_k=10):
            assert h["score"] > 0

    def test_top_k生效(self, retriever):
        assert len(retriever.search("报销", top_k=1)) <= 1
        assert len(retriever.search("报销", top_k=3)) <= 3

    def test_负样本是有分的_规则闸挡不住(self, retriever):
        """这条测的是「闸一为什么形同虚设」。

        「公司股价多少」在 52 份制度文档里根本不存在，但它照样能匹配到
        「快递…公司不承担…」这类含「公司」的块，而且分数高于 MIN_SCORE。
        所以拦这类问题只能靠模型自己说「未提及」，靠分数切一刀没用
        （evals/README 里「闸一漏放率 81%」就是这个现象）。
        """
        hits = retriever.search("公司股价多少", top_k=3)
        assert hits, "如果这里零命中了，说明打分被改强了，回来更新边界文档"
        assert hits[0]["score"] >= rag_lite.MIN_SCORE

    def test_口语词序死角_答案所在小节进不了候选(self, retriever):
        """不是要求，是给能力边界留证据。

        「两人一间」切出的 bigram 是 两人/人一/一间，永远切不出「人间」。
        所以问「几人间」时，含答案的《员工宿舍/二、住宿标准》得分是 0，
        压根进不了候选；检索只能返回同文档的「一、申请条件」，
        模型拿这段去答，自然答不出几人间。

        注意失败形态是「串到同文档别的节」，不是「零命中」——
        这两种表现很容易混，写文档时别弄错。
        哪天这条过了，说明别名表或分词改了，记得回来更新 evals/README 的边界表。
        """
        hits = retriever.search("员工宿舍是几人间", top_k=3)
        assert hits, "如果这里零命中了，说明打分逻辑变了"
        assert "二、住宿标准" not in [h["section"] for h in hits]


class TestBM25:
    def test_用自己的原文去查_自己能进前三(self, retriever):
        for idx in (0, 40, 100):
            scores = retriever.bm25.score(retriever.chunks[idx]["text"])
            top3 = sorted(range(len(scores)), key=lambda i: -scores[i])[:3]
            assert idx in top3

    def test_空查询全是零分(self, retriever):
        assert all(s == 0 for s in retriever.bm25.score(""))

    def test_越稀有的词idf越高(self, retriever):
        df = Counter()
        for d in retriever.bm25.docs:
            for t in set(d):
                df[t] += 1
        common = df.most_common(1)[0][0]
        rare = df.most_common()[-1][0]
        assert retriever.bm25.idf[rare] > retriever.bm25.idf[common]
