r"""评测入口。

两种跑法：

    # 只跑检索层（秒级，不需要模型，可以进 CI）
    .\.venv\Scripts\python.exe evals\run_eval.py

    # 连端到端一起跑（需要 ollama serve + 模型已 pull，1~3 分钟）
    .\.venv\Scripts\python.exe evals\run_eval.py --with-llm

    # 只校验标注有没有写错（文件/小节是否真的存在）
    .\.venv\Scripts\python.exe evals\run_eval.py --validate

结果写到 evals/report.md，同时打印到终端。
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # 让 import rag_lite 能找到项目根

import rag_lite                                # noqa: E402
import metrics                                 # noqa: E402

CASES_PATH = HERE / "cases.jsonl"
REPORT_PATH = HERE / "report.md"               # 最近一次的副本，方便直接打开
RUNS_DIR = HERE / "runs"                       # 每次跑都存一份快照，永不覆盖
TOP_K = 5                                      # 评测时多看几位，好算 MRR

# 三个方案，用来回答「别名表和数字归一化到底值几个点」
VARIANTS = [
    ("raw（无别名、不归一数字）", dict(alias=False, numbers=False)),
    ("+ 别名表", dict(alias=True, numbers=False)),
    ("+ 别名表 + 数字归一化（当前线上）", dict(alias=True, numbers=True)),
]


# ---------------- 读入与校验 ----------------

def load_cases():
    cases = []
    for lineno, line in enumerate(CASES_PATH.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"cases.jsonl 第 {lineno} 行不是合法 JSON：{e}")
    return cases


def validate(cases, retriever):
    """标注最容易出的错：文件名或小节名写错，导致这条用例永远不可能命中。"""
    files = {c["file"] for c in retriever.chunks}
    sections = {(c["file"], c["section"]) for c in retriever.chunks}
    problems = []
    seen_ids = set()

    for c in cases:
        cid = c["id"]
        if cid in seen_ids:
            problems.append(f"[{cid}] id 重复")
        seen_ids.add(cid)

        if c["should_refuse"]:
            if c.get("expect_files") or c.get("facts"):
                problems.append(f"[{cid}] 负样本不该有 expect_files / facts")
            continue

        if not c.get("expect_files"):
            problems.append(f"[{cid}] 正例缺 expect_files")
        for f in c.get("expect_files") or []:
            if f not in files:
                problems.append(f"[{cid}] 文件不存在：{f}")
        for s in c.get("expect_sections") or []:
            if not any((f, s) in sections for f in c.get("expect_files") or []):
                problems.append(f"[{cid}] 小节不存在：{s}")
        if not c.get("facts"):
            problems.append(f"[{cid}] 正例缺 facts（端到端没法判对错）")
    return problems


# ---------------- 可消融的检索器 ----------------

class VariantRetriever(rag_lite.Retriever):
    """继承线上检索器，只覆盖查询归一化那一步，用来做消融。

    故意不改 rag_lite.py：评测应该观察实现，而不是修改实现。
    """

    def __init__(self, alias=True, numbers=True):
        super().__init__()
        self.use_alias = alias
        self.use_numbers = numbers

    def _normalize(self, query):
        if self.use_alias:
            for k, v in rag_lite.QUERY_ALIASES.items():
                query = query.replace(k, v)
        if self.use_numbers:
            query = rag_lite.normalize_numbers(query)
        return query


# ---------------- 检索层评测 ----------------

def run_retrieval(retriever, cases, k=TOP_K):
    rows = []
    for c in cases:
        hits = retriever.search(c["question"], top_k=k)
        rows.append({
            "case": c,
            "hits": hits,
            "top1": hits[0]["score"] if hits else 0.0,
            "rank": None if c["should_refuse"] else metrics.gold_rank(hits, c),
            "neg": bool(c["should_refuse"]),
        })

    pos = [r for r in rows if not r["neg"]]
    neg = [r for r in rows if r["neg"]]
    pos_scores = [r["top1"] for r in pos]
    neg_scores = [r["top1"] for r in neg]
    ranks = [r["rank"] for r in pos]

    summary = {
        "用例数": len(rows),
        "正例数": len(pos),
        "负例数": len(neg),
        "recall@1": metrics.recall_at_k(ranks, 1),
        "recall@3": metrics.recall_at_k(ranks, 3),
        "MRR": metrics.mrr(ranks),
    }
    summary.update(metrics.gate_stats(pos_scores, neg_scores, rag_lite.MIN_SCORE))
    return summary, rows, pos_scores, neg_scores


def by_tag(rows):
    """分标签看召回，定位「哪一类问题最差」。"""
    out = {}
    for r in rows:
        for t in r["case"].get("tags") or []:
            out.setdefault(t, []).append(r)
    table = []
    for tag, rs in sorted(out.items()):
        pos = [r for r in rs if not r["neg"]]
        ranks = [r["rank"] for r in pos]
        table.append({
            "标签": tag,
            "用例数": len(rs),
            "正例数": len(pos),
            "recall@3": metrics.recall_at_k(ranks, 3) if pos else None,
        })
    return table


# ---------------- 端到端评测 ----------------

def run_end_to_end(retriever, cases, limit=None):
    todo = cases if limit is None else cases[:limit]
    rows = []
    for i, c in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            r = rag_lite.answer(c["question"], retriever=retriever)
            err = ""
        except Exception as e:                       # 模型没开 / 超时
            r = {"answer": "", "sources": [], "refused": True}
            err = f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0

        refused = r["refused"]
        if c["should_refuse"]:
            ok = refused and not err           # 该拒就拒
        else:
            ok = (not refused) and (not err) and metrics.facts_hit(r["answer"], c["facts"])

        rows.append({
            "case": c,
            "answer": r["answer"],
            "refused": refused,
            "error": err,
            "ok": ok,
            "latency": dt,
            "citation_precision": metrics.citation_precision(r["sources"], c),
        })
        print(f"  [{i}/{len(todo)}] {'OK ' if ok else 'FAIL'} {c['id']} "
              f"{dt:4.1f}s  {c['question']}", file=sys.stderr)

    pos = [r for r in rows if not r["case"]["should_refuse"]]
    neg = [r for r in rows if r["case"]["should_refuse"]]
    answered = [r for r in pos if not r["refused"]]

    # 引用精确率：返回的出处里有几成是对的。只在答出来的样本上算。
    citations = [r["citation_precision"] for r in answered
                 if r["citation_precision"] is not None]

    summary = {
        "用例数": len(rows),
        "准确率": metrics.rate(sum(r["ok"] for r in rows), len(rows)),
        # 负例里答了 = 编答案，这是最严重的一类错
        "误答率": metrics.rate(sum(1 for r in neg if not r["refused"]), len(neg)),
        # 正例里拒了 = 该答没答
        "误拒率": metrics.rate(sum(1 for r in pos if r["refused"]), len(pos)),
        "事实命中率": metrics.rate(
            sum(1 for r in answered if metrics.facts_hit(r["answer"], r["case"]["facts"])),
            len(answered)),
        "引用精确率": round(sum(citations) / len(citations), 3) if citations else None,
        "平均延迟(s)": round(sum(r["latency"] for r in rows) / len(rows), 2) if rows else 0,
        "调用异常数": sum(1 for r in rows if r["error"]),
    }
    return summary, rows


# ---------------- 报告 ----------------

def markdown_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def build_report(cases, retriever, ablations, tag_table, e2e):
    p = metrics.pct
    lines = ["# 评测报告", ""]
    lines.append(f"- 本次范围：**{'检索层 + 端到端' if e2e else '仅检索层（没跑模型）'}**")
    lines.append(f"- 用例数：**{len(cases)}**"
                 f"（正例 {sum(1 for c in cases if not c['should_refuse'])}"
                 f" / 负例 {sum(1 for c in cases if c['should_refuse'])}）")
    lines.append(f"- 语料：{len({c['file'] for c in retriever.chunks})} 份文档，"
                 f"{len(retriever.chunks)} 个检索块")
    lines.append(f"- 检索方式：BM25（bigram 分词），评测取 top-{TOP_K}")
    lines.append(f"- 当前规则闸阈值：MIN_SCORE = {rag_lite.MIN_SCORE}")
    lines.append("")

    # 1. 消融
    lines += ["## 1. 检索层：消融对比", ""]
    rows = []
    for name, s in ablations:
        rows.append([name, p(s["recall@1"]), p(s["recall@3"]), s["MRR"],
                     p(s["误拒率"]), p(s["漏放率"])])
    lines.append(markdown_table(
        ["方案", "recall@1", "recall@3", "MRR", "闸一误拒率", "闸一漏放率"], rows))
    lines.append("")

    # 2. 闸一
    lines += ["## 2. 闸一（纯规则拒答）是否站得住", ""]
    main = ablations[-1][1]
    lines.append(f"- 正例最高分中位数 **{main['正例最高分中位数']}**，"
                 f"负例最高分中位数 **{main['负例最高分中位数']}**")
    sweep = metrics.threshold_sweep(*main["_scores"])
    if sweep:
        lines.append(f"- 单靠检索分数切一刀的最佳阈值是 **{sweep['阈值']}**："
                     f"能放过 {p(sweep['放过正例'])} 的正例、挡住 {p(sweep['挡住负例'])} 的负例"
                     f"（F1 {sweep['f1']}）")
        lines.append(f"- 也就是说，**单看分数两类的区间是重叠的**，阈值只能当止损，"
                     f"判断「够不够」必须留给第二道闸——设计时的假设现在有数据支撑了。")
    lines.append("")

    # 3. 分标签
    lines += ["## 3. 分标签召回", ""]
    lines.append(markdown_table(
        ["标签", "用例数", "正例数", "recall@3"],
        [[t["标签"], t["用例数"], t["正例数"],
          p(t["recall@3"]) if t["recall@3"] is not None else "—"] for t in tag_table]))
    lines.append("")

    # 4. 端到端
    if e2e:
        s, rows_e2e = e2e
        lines += ["## 4. 端到端（含模型）", ""]
        lines.append(markdown_table(["指标", "数值"], [
            ["整体准确率", p(s["准确率"])],
            ["**误答率**（负例编了答案）", p(s["误答率"])],
            ["**误拒率**（正例被拒）", p(s["误拒率"])],
            ["事实命中率（答出来的里面）", p(s["事实命中率"])],
            ["引用精确率（返回的出处有几成对）",
             "—" if s["引用精确率"] is None else p(s["引用精确率"])],
            ["平均延迟", f"{s['平均延迟(s)']} s"],
            ["调用异常", s["调用异常数"]],
        ]))
        lines.append("")
        bad = [r for r in rows_e2e if not r["ok"]]
        if bad:
            lines += [f"### 失败用例（{len(bad)} / {len(rows_e2e)}）", ""]
            lines.append(markdown_table(
                ["id", "问题", "该拒？", "实际拒？", "回答"],
                [[r["case"]["id"], r["case"]["question"],
                  "是" if r["case"]["should_refuse"] else "否",
                  "是" if r["refused"] else "否",
                  (r["answer"] or r["error"]).replace("\n", " ")[:60]] for r in bad]))
            lines.append("")
    else:
        lines += ["## 4. 端到端（含模型）", "",
                  "本次未跑。加 `--with-llm` 并确保 ollama 已启动后可跑。", ""]

    return "\n".join(lines)


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true", help="连端到端一起跑（需要模型服务）")
    ap.add_argument("--limit", type=int, default=None, help="端到端只跑前 N 条，先试水")
    ap.add_argument("--validate", action="store_true", help="只校验标注，不跑评测")
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--tag", default=None,
                    help="给这次结果起个名字，存到 evals/runs/<tag>.md，不写就按时间戳")
    ap.add_argument("--no-report", action="store_true", help="不写文件，只打屏")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = load_cases()
    base = rag_lite.Retriever()

    problems = validate(cases, base)
    if problems:
        print(f"标注校验发现 {len(problems)} 个问题：", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        if args.validate:
            raise SystemExit(1)
    if args.validate:
        print(f"标注校验通过：{len(cases)} 条用例，"
              f"{len({c['file'] for c in base.chunks})} 份文档，{len(base.chunks)} 个检索块")
        return

    # 检索层：三个方案各跑一遍
    ablations, main_rows = [], None
    print("检索层评测中……", file=sys.stderr)
    for name, kw in VARIANTS:
        retriever = VariantRetriever(**kw)
        summary, rows, pos_scores, neg_scores = run_retrieval(retriever, cases, args.k)
        summary["_scores"] = (pos_scores, neg_scores)
        ablations.append((name, summary))
        main_rows = rows
        print(f"  {name}: recall@3={metrics.pct(summary['recall@3'])}", file=sys.stderr)

    tag_table = by_tag(main_rows)

    e2e = None
    if args.with_llm:
        print("端到端评测中（每条要等模型）……", file=sys.stderr)
        e2e = run_end_to_end(base, cases, args.limit)

    report = build_report(cases, base, ablations, tag_table, e2e)
    if not args.no_report:
        # 每次跑都留一份独立快照，重跑不会把上一次的结果冲掉；report.md 只是最新一份的副本
        tag = args.tag or datetime.now().strftime("%Y%m%d-%H%M%S")
        RUNS_DIR.mkdir(exist_ok=True)
        snapshot = RUNS_DIR / f"{tag}.md"
        snapshot.write_text(report, encoding="utf-8")
        REPORT_PATH.write_text(report, encoding="utf-8")
        print(f"\n快照已存到 {snapshot}", file=sys.stderr)
        print(f"（report.md 是最近一次的副本，会被覆盖；对比历史请看 runs/）", file=sys.stderr)
    print()
    print(report)

    # 失败用例：检索层没命中的，直接列出来，方便照着修
    bad = [r for r in main_rows if not r["neg"] and (r["rank"] is None or r["rank"] > 3)]
    if bad:
        print("\n## 检索未进 top-3 的用例", file=sys.stderr)
        for r in bad:
            head = (f"{r['hits'][0]['file']} · {r['hits'][0]['section']}"
                    if r["hits"] else "无命中")
            print(f"  {r['case']['id']:4} rank={r['rank']} top1={r['top1']:<6} "
                  f"{r['case']['question']}  → 实际第一名：{head}", file=sys.stderr)


if __name__ == "__main__":
    main()
