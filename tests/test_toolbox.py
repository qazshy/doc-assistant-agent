"""三个工具本身：检索、精读、算数，以及它们各自的熔断。

这一层是 agent 的"手脚"。模型再聪明，工具返回错东西它也救不回来；
工具返回太啰嗦或者不收敛，模型就会绕圈。所以这里的断言比模型层更硬。
"""

import agent
from conftest import chunk


class SequentialRetriever:
    """按顺序吐不同结果的检索器，用来模拟"换了个说法，查到新东西"。"""

    def __init__(self, batches):
        self.batches = list(batches)
        self.chunks = [c for b in batches for c in b]

    def search(self, query, top_k=3):
        return self.batches.pop(0) if self.batches else []


class TestSearchPolicy:
    def test_命中后有文件_小节_原文(self, box):
        out = box.search_policy("住宿费上限")
        assert "差旅报销.md" in out
        assert "一、住宿费上限" in out
        assert "600" in out

    def test_命中的块被记进touched当成出处候选(self, box):
        box.search_policy("住宿费上限")
        assert any(c["file"] == "差旅报销.md" for c in box.touched)

    def test_零命中时报出还能再试几次(self, box):
        # 「食堂几点开饭」一个词都命中不了（bigram 词序死角，见 test_retrieval）
        assert "最多再试 2 次" in box.search_policy("食堂几点开饭")
        assert "最多再试 1 次" in box.search_policy("食堂几点开饭")

    def test_连续三次零命中就劝它收手(self, box):
        box.search_policy("食堂几点开饭")
        box.search_policy("食堂几点开饭")
        out = box.search_policy("食堂几点开饭")
        assert "连续 3 次" in out
        assert "资料中未提及" in out

    def test_中间命中一次就把连续计数清零(self, box):
        box.search_policy("食堂几点开饭")
        assert box.empty_streak == 1
        box.search_policy("住宿费上限")
        assert box.empty_streak == 0
        assert "最多再试 2 次" in box.search_policy("食堂几点开饭")

    def test_同一个小节被反复查出来算没有新信息(self, box):
        box.search_policy("住宿费上限")
        assert box.same_top_streak == 0
        box.search_policy("住宿费上限是多少")      # 措辞不同，top1 还是同一块
        assert box.same_top_streak == 1

    def test_换出不同小节就重置(self):
        r = SequentialRetriever([
            [chunk(section="一、住宿费上限")],
            [chunk(section="一、住宿费上限")],
            [chunk(section="四、餐费与补贴")],
        ])
        b = agent.ToolBox(r)
        b.search_policy("a")
        b.search_policy("b")
        assert b.same_top_streak == 1
        b.search_policy("c")
        assert b.same_top_streak == 0

    def test_结果太长会截断(self):
        long_hit = chunk(text="正文" * 2000)
        b = agent.ToolBox(SequentialRetriever([[long_hit]]))
        out = b.search_policy("查")
        assert len(out) <= agent.MAX_RESULT_CHARS + len("……（已截断）")
        assert out.endswith("（已截断）")


class TestReadDocument:
    def test_不存在的文件名会列出可选文档(self, box):
        out = box.read_document("不存在的文档.md")
        assert "没有叫" in out
        assert "份" in out

    def test_只给文件名时列出小节_不记为读过(self, box):
        before = len(box.touched)
        out = box.read_document("差旅报销.md")
        assert "一、住宿费上限" in out
        assert "要读哪一节" in out
        assert len(box.touched) == before, "只列目录不算读到了内容，不该进出处候选"

    def test_给小节时返回正文并记进touched(self, box):
        out = box.read_document("差旅报销.md", "一、住宿费上限")
        assert "600" in out
        assert any(c["section"] == "一、住宿费上限" for c in box.touched)

    def test_小节名可以只给半截(self, box):
        out = box.read_document("差旅报销.md", "住宿费上限")
        assert "600" in out

    def test_小节不存在时提示现有小节(self, box):
        out = box.read_document("差旅报销.md", "九、不存在")
        assert "没有含" in out
        assert "一、住宿费上限" in out

    def test_文件名带空格也能认(self, box):
        out = box.read_document("  差旅报销.md  ")
        assert "差旅报销.md" in out


class TestDispatch:
    def test_按名字分发(self, box):
        assert "=" in box.call("calc", {"expression": "1+1"})

    def test_未知工具返回提示_不抛异常(self, box):
        out = box.call("delete_everything", {})
        assert "没有叫" in out
        assert "search_policy" in out

    def test_参数不对返回提示_不抛异常(self, box):
        # 模型少传参数是常态，这里必须变成一句人话喂回去，而不是崩掉整轮
        out = box.call("search_policy", {})
        assert "参数不对" in out


class TestRemember:
    def test_同一块不重复记(self, box):
        c = chunk()
        box._remember(c)
        box._remember(c)
        assert len(box.touched) == 1

    def test_不同小节分别记(self, box):
        box._remember(chunk(section="一、住宿费上限"))
        box._remember(chunk(section="四、餐费与补贴"))
        assert len(box.touched) == 2


class TestReset:
    def test_reset清掉一轮的计数_但保留出处候选(self, box):
        """MCP 服务是长驻进程，没有「一次提问」的边界，只能显式清。

        不清的后果很具体：calc 用满两次之后，那个进程里再也算不了数。
        """
        box.calc("1+1")
        box.calc("2+2")
        box.empty_streak = 2
        box.same_top_streak = 2
        box.last_top = ("a.md", "一")
        box._remember(chunk())

        assert "两次" in box.calc("3+3"), "预算用完了"

        box.reset()
        assert box.calc_used == 0
        assert box.empty_streak == 0
        assert box.same_top_streak == 0
        assert box.last_top is None
        assert len(box.touched) == 1, "已经摸过的块还能当出处候选，别清"
        assert box.calc("3+3").endswith("= 6")
