"""轻量 RAG：切块 → 关键词打分 → 取前几段 → 拼 prompt → 问模型。

刻意不做的事：
  - 不用向量库、不用 embedding、不用 torch
  - 不用 rerank
  - 不在这一层做工具调用（工具循环在 agent.py，评测在 evals/）

只做四件事：能检索、能回答、能标出处、答不出来要拒答。
"""

import math
import re
from collections import Counter
from pathlib import Path

from config import MODEL, BASE_URL, API_KEY      # 必须早于 litellm 导入，见 config.py

DOCS_DIR = Path(__file__).parent / "data" / "docs"

# 第一道闸的阈值：低于它直接拒答，不进模型。
# 本来凭感觉设在 0.5。用 115 条标注集扫过阈值曲线后确认：
# 正例最高分中位数 16.4，负例 3.75，理论上切在 4.5 左右能挡住 69% 的负例。
# 但端到端实测下来，提到 4.5 只会把误拒率从 9.1% 顶到 12.1%，
# 而误答率一直是 0%——因为 3B 模型自己就会拒答，规则闸提前拦是白亏。
# 所以保持 0.5：只挡「几乎零命中」，够不够交给第二道闸。
# 换成按量计费的云端模型时再考虑提到 4.5，省的是调用费不是准确率。
MIN_SCORE = 0.5

# 用户嘴里的词和文档里的词常常对不上：问"餐补"，文档写的是"餐费补贴"。
# 检索前先把问题里的口语换成文档里的说法，只替换问题，不动原文。
QUERY_ALIASES = {
    "餐补": "餐费 补贴",
    "打车": "市内交通",
    "机票": "飞机",
    "差旅": "出差",
    "薪水": "工资",
    "涨薪": "工资",
    "请年假": "年休假",
    "年假": "年休假 带薪年休假",
    "报销单": "报销",
}

# 中文数字 → 阿拉伯数字。用户问「三万」，文档写的是「5 万元」，
# 不归一化的话模型要在脑子里换算档位，小模型经常算错、干脆拒答。
_CN = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
       "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn2int(s):
    """只处理 1～99 的常见说法：三 / 十 / 十五 / 二十 / 二十三。"""
    if not s:
        return None
    if "十" in s:
        a, _, b = s.partition("十")
        tens = _CN.get(a, 1) if a else 1
        ones = _CN.get(b, 0) if b else 0
        return tens * 10 + ones
    if all(ch in _CN for ch in s):
        num = 0
        for ch in s:
            num = num * 10 + _CN[ch]
        return num
    return None


def normalize_numbers(text):
    """把「三万」「十五万」这类说法换成「3万」「15万」，方便和文档里的写法对上。"""
    def repl(m):
        n = _cn2int(m.group(1))
        return f"{n}{m.group(2)}" if n is not None else m.group(0)

    return re.sub(r"([零一二两三四五六七八九十]{1,3})(万|千)", repl, text)


# ---------------- 1. 把文档切成小块 ----------------

def load_chunks():
    """每份 md 按二级标题（##）切块，一块就是检索的最小单位。"""
    chunks = []
    for f in sorted(DOCS_DIR.glob("*.md")):
        cur_section = f.stem
        buf = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if buf:
                    chunks.append({"file": f.name, "section": cur_section,
                                   "text": "\n".join(buf).strip()})
                cur_section = line[3:].strip()
                buf = []
            elif line.startswith("# "):
                continue          # 一级标题只是文档名，不算内容
            else:
                buf.append(line)
        if buf:
            chunks.append({"file": f.name, "section": cur_section,
                           "text": "\n".join(buf).strip()})
    return [c for c in chunks if c["text"]]


# ---------------- 2. 把一句话切成可比较的"词" ----------------

def tokenize(text):
    """中文按「相邻两字」切，英文和数字按整词切。

    为什么不切词？中文分词要额外的库，还容易切错（"报销"切成"报"和"销"）。
    相邻两字（bigram）不需要任何依赖，对短文本检索够用。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)                   # 英文、数字
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):         # 连续汉字
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i:i + 2])
    return tokens


# ---------------- 3. BM25 打分 ----------------

class BM25:
    """经典的词频打分公式。核心思想：词越稀有、在这块里出现越多，这块就越相关。"""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [tokenize(t) for t in texts]    # 列表的列表，每个元素是每一块的词列表
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.N)    #平均块长
        self.tf = [Counter(d) for d in self.docs]   # 注意Counter是计数器，类型是字典，tf是字典的列表

        # tf是块内频率，按词计数，df是文档频率，按块计数，idf是由tf和df计算出的稀有度
        df = Counter()
        for d in self.docs:
            for t in set(d):
                df[t] += 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query):
        q = tokenize(query)
        out = []
        for i, d in enumerate(self.docs):   # 遍历每个块
            dl = len(d)
            s = 0.0
            for t in q:     # 遍历问题分词
                f = self.tf[i].get(t, 0)
                if not f:
                    continue
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


# ---------------- 4. 检索器 ----------------

class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        if not self.chunks:
            raise RuntimeError(f"没读到任何文档，请检查 {DOCS_DIR} 是否存在 .md 文件")
        self.bm25 = BM25([c["text"] for c in self.chunks])

    @staticmethod
    def _normalize(query):      # 问题预处理
        """把问题里的口语说法换成文档里的说法。"""
        for k, v in QUERY_ALIASES.items():
            query = query.replace(k, v)
        return normalize_numbers(query)

    def search(self, query, top_k=3):
        scores = self.bm25.score(self._normalize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [{"score": round(scores[i], 2), **self.chunks[i]} for i in order if scores[i] > 0]


# ---------------- 5. 拼 prompt ----------------

def build_prompt(question, hits):
    blocks = []
    for h in hits:
        blocks.append(f"【{h['file']} · {h['section']}】\n{h['text']}")
    material = "\n\n".join(blocks)
    return [
        {"role": "system", "content":
            "你是一个公司制度问答助手。只能依据用户提供的资料回答，禁止使用资料以外的知识。\n"
            "资料里的规定常按金额、天数、工龄分档，请先判断问题里的数字落在哪一档，再回答那一档的规定。\n"
            "例如资料写「5 万元以下由部门负责人审批」，问到 3 万元，就回答由部门负责人审批。\n"
            "如果资料按条件分档、而问题又没给出这个条件（比如没说自己工龄），就把各档一并说清，不要只挑一个数字。\n"
            "用户的问法可能和资料里的写法不一样（例如问「能坐二等座吗」，资料写的是「高铁限二等座」）。"
            "只要资料写明了相关做法，就据此直接回答可以或不可以，不要因为问法不同就回复未提及。\n"
            "只有当资料完全没有涉及这个问题时，才只回复这一句：资料中未提及。\n"
            "回答要简短，用中文，不要编造数字。"},
        {"role": "user", "content": f"资料：\n{material}\n\n问题：{question}"},
    ]


# ---------------- 6. 对外唯一入口 ----------------

REFUSAL = "资料中未提及。"


def says_not_found(text, max_len=20):
    """模型这句话是不是在说「资料里没有」。

    以前这里写的是 `"未提及" in text`，看着够用，其实会把正确答案整条丢掉：
    答案里只要出现这三个字（「制度未提及实习生，但……」「资料没有提及婚假」
    这类句式很常见），一道答对的题就被判成拒答。3B 尤其爱在末尾补一句
    「上述资料未提及的部分请咨询人事」，等于自己触发误拒。

    真正的拒答很短，而且以标准句开头。所以只认两种情况：
      - 整句以 REFUSAL 开头（模型照抄了 prompt 里那句）
      - 很短（不超过 max_len 个字符）且含「未提及」
    """
    t = " ".join(text.split())
    if not t:
        return False
    if t.startswith(REFUSAL):
        return True
    return len(t) <= max_len and "未提及" in t


def attribute_sources(answer, hits, min_coverage=0.4):
    """按答案和每块的字面重合度，判断到底用了哪几块。

    为什么不让模型自己标出处：试过了。在 prompt 里加一条「回答末尾写出处：【文件 · 小节】」，
    引用精确率确实从 36.4% 涨到 98.8%，但整体准确率从 89.6% 掉到 80.9%——
    3B 模型的容量被格式要求挤掉了，档位类问题直接答反。7B 以上可以走那条路，
    3B 走不通，所以这里改用不占模型容量的词面回填：不改 prompt，只事后比字。

    coverage = 答案里有多少比例的词，在这块原文里出现过。
    """
    atoks = set(tokenize(answer))
    if not atoks or not hits:
        return []
    scored = []
    for h in hits:
        htoks = set(tokenize(h["text"]))
        scored.append((len(atoks & htoks) / len(atoks), h))
    scored.sort(key=lambda x: x[0], reverse=True)

    kept = [h for cov, h in scored if cov >= min_coverage]
    if not kept:                      # 答案全是同义改写、一个字都没重合 → 至少留最高分那块
        kept = [scored[0][1]]
    return kept


def answer(question, retriever=None, top_k=3):
    """输入一个问题，返回 {answer, sources, hits, refused, reason}。"""
    from litellm import completion      # 放在函数里，是为了让启动更快

    retriever = retriever or Retriever()
    hits = retriever.search(question, top_k=top_k)

    # 第一道闸：一个词都没命中，或者最高分太低 → 直接拒答，不浪费一次模型调用
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"answer": REFUSAL, "sources": [], "hits": hits,
                "refused": True,
                "reason": f"最高分 {hits[0]['score'] if hits else 0} < {MIN_SCORE}"}

    resp = completion(model=MODEL, api_key=API_KEY, base_url=BASE_URL,
                      messages=build_prompt(question, hits),
                      temperature=0.2, timeout=120)
    text = (resp.choices[0].message.content or "").strip()

    # 第二道闸：模型自己说没找到 → 统一成标准拒答
    if says_not_found(text):
        return {"answer": REFUSAL, "sources": [], "hits": hits,
                "refused": True, "reason": "模型判定资料不足"}

    # 出处：只报回答案里真的用到的块。
    # 以前是 top-3 全列，所以「出处」里混着没被用到的资料，引用精确率被结构性压在 1/3。
    sources = [{"file": h["file"], "section": h["section"], "score": h["score"]}
               for h in attribute_sources(text, hits)]
    return {"answer": text, "sources": sources, "hits": hits, "refused": False, "reason": ""}


# ---------------- 自测：打印分数，好定 MIN_SCORE ----------------

if __name__ == "__main__":
    r = Retriever()
    print(f"共 {len(r.chunks)} 块\n")
    for q in ["出差住宿一晚能报多少", "年假有几天", "采购 3 万要谁审批",
              "公司股价多少", "年终奖什么时候发", "食堂几点开饭"]:
        hits = r.search(q, top_k=3)
        top = hits[0]["score"] if hits else 0
        head = f"{hits[0]['file']} · {hits[0]['section']}" if hits else "无命中"
        print(f"{q:<20} 最高分={top:<7} 命中={head}")