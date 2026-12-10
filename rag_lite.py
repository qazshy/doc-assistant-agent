"""轻量 RAG：切块 → 关键词打分 → 取前几段 → 拼 prompt → 问模型。

刻意不做的事：
  - 不用向量库、不用 embedding、不用 torch
  - 不用 rerank
  - 不做评测集

只做四件事：能检索、能回答、能标出处、答不出来要拒答。
"""

import math
import re
from collections import Counter
from pathlib import Path

from config import MODEL, BASE_URL, API_KEY      # 必须早于 litellm 导入，见 config.py

DOCS_DIR = Path(__file__).parent / "data" / "docs"

# 第一道闸的阈值：低于它直接拒答，不进模型。
# 注意这个值不能设高。语料扩到 52 份后，不相关的问题也能拿到 3 分以上
# （"公司股价多少"最高分 3.75），而真正的正例最低只有 1.7 分左右，两者区间是重叠的。
# 所以这里只挡「几乎零命中」，够不够判断交给模型（第二道闸）。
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
        self.docs = [tokenize(t) for t in texts]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.N)
        self.tf = [Counter(d) for d in self.docs]

        df = Counter()
        for d in self.docs:
            for t in set(d):
                df[t] += 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query):
        q = tokenize(query)
        out = []
        for i, d in enumerate(self.docs):
            dl = len(d)
            s = 0.0
            for t in q:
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
    def _normalize(query):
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


def answer(question, retriever=None, top_k=3):
    """输入一个问题，返回 {answer, sources, hits, refused, reason}。"""
    from litellm import completion      # 放在函数里，是为了让启动更快

    retriever = retriever or Retriever()
    hits = retriever.search(question, top_k=top_k)

    # 第一道闸：一个词都没命中，或者最高分太低 → 直接拒答，不浪费一次模型调用
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"answer": REFUSAL, "sources": [], "hits": hits,
                "refused": True, "reason": f"最高分 {hits[0]['score'] if hits else 0} < {MIN_SCORE}"}

    resp = completion(model=MODEL, api_key=API_KEY, base_url=BASE_URL,
                      messages=build_prompt(question, hits),
                      temperature=0.2, timeout=120)
    text = (resp.choices[0].message.content or "").strip()

    # 第二道闸：模型自己说没找到 → 统一成标准拒答
    if "资料中未提及" in text or "未提及" in text:
        return {"answer": REFUSAL, "sources": [], "hits": hits,
                "refused": True, "reason": "模型判定资料不足"}

    # 出处：只报回真正被检索用的那几块
    sources = [{"file": h["file"], "section": h["section"], "score": h["score"]} for h in hits]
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