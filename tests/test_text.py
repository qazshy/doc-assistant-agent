"""文本预处理：别名替换、中文数字归一化、bigram 分词。

这一层是纯函数，没有任何依赖，是最该被测试钉死的地方——
它是检索质量的地基，改一行别名表可能悄悄影响几十条检索结果。
"""

import re

import pytest

import rag_lite


class TestNumberNormalize:
    @pytest.mark.parametrize("raw, expected", [
        ("三万", "3万"),
        ("五万", "5万"),
        ("十五万", "15万"),
        ("二十五万", "25万"),
        ("两千", "2千"),
        ("一万五千", "1万5千"),          # 两条分别替换，不追求整体语义
    ])
    def test_常见说法都能换成阿拉伯数字(self, raw, expected):
        assert rag_lite.normalize_numbers(raw) == expected

    @pytest.mark.parametrize("raw", ["没有数字", "一百", "abc", "三天"])
    def test_不认识的写法原样返回_不报错(self, raw):
        # 「三天」不该被换成 3 天：天数不归这里管，换了反而破坏原句
        assert rag_lite.normalize_numbers(raw) == raw

    def test_十位数(self):
        assert rag_lite._cn2int("十五") == 15
        assert rag_lite._cn2int("二十") == 20
        assert rag_lite._cn2int("二十三") == 23
        assert rag_lite._cn2int("十") == 10

    def test_空串返回None(self):
        assert rag_lite._cn2int("") is None


class TestAlias:
    @pytest.mark.parametrize("asked, contains", [
        ("年假有几天", "年休假"),
        ("餐补多少", "餐费"),
        ("差旅标准", "出差"),
        ("报销单丢了", "报销"),
        ("机票能报吗", "飞机"),
    ])
    def test_口语词会被换成文档里的说法(self, asked, contains):
        assert contains in rag_lite.Retriever._normalize(asked)

    def test_替换后再归一化数字(self):
        # 两步是串起来的：先换词、再换数字。顺序错了这里会挂
        assert "3万" in rag_lite.Retriever._normalize("采购三万")

    def test_不相关的问题一个字都不动(self):
        q = "试用期多长"
        assert rag_lite.Retriever._normalize(q) == q


class TestTokenize:
    def test_中文按相邻两字切(self):
        assert rag_lite.tokenize("食堂") == ["食堂"]
        assert rag_lite.tokenize("开饭") == ["开饭"]

    def test_四字词切三个bigram(self):
        assert rag_lite.tokenize("住宿标准") == ["住宿", "宿标", "标准"]

    def test_单字保留(self):
        assert rag_lite.tokenize("人") == ["人"]

    def test_英文和数字整词保留(self):
        assert rag_lite.tokenize("OA 系统 30 天") == ["oa", "30", "系统", "天"]

    def test_大小写归一(self):
        assert rag_lite.tokenize("OA") == rag_lite.tokenize("oa")

    def test_标点不产生空串(self):
        assert "" not in rag_lite.tokenize("住宿，标准。")

    def test_词序死角_人间切不出来(self):
        # 这条不是要求，是给能力边界留证据：
        # 「两人一间」切出的是 两人/人一/一间，永远切不出「人间」，
        # 所以问「几人间」检索不到——除非在别名表里补一条。
        assert "人间" not in rag_lite.tokenize("两人一间")
        assert "一间" in rag_lite.tokenize("两人一间")
