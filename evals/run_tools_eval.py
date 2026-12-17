r"""工具调用（agent.py）评测。

和 run_eval.py 分开，是因为跑法不一样：这里每道题要跑一整圈工具循环，
一份用例同时评两套系统（单轮 rag_lite 和工具循环 agent），好回答
「加这一堆东西到底换了几个点」。

    # 只校验标注（不调模型，秒级）
    .\.venv\Scripts\python.exe evals\run_tools_eval.py --validate

    # 全量 20 条，两套系统各跑一遍（1~3 分钟）
    .\.venv\Scripts\python.exe evals\run_tools_eval.py

    # 只跑前 5 条试水
    .\.venv\Scripts\python.exe evals\run_tools_eval.py --limit 5

    # 只跑一套
    .\.venv\Scripts\python.exe evals\run_tools_eval.py --only agent

结果写到 evals/runs/tools-<tag>.md，同时打印到终端。
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import rag_lite                                # noqa: E402
import metrics                                 # noqa: E402
import agent                                   # noqa: E402

CASES_PATH = HERE / "cases_tools.jsonl"
RUNS_DIR = HERE / "runs"
TOOL_NAMES = {"search_policy", "read_document", "calc"}


# ---------------- 读入与校验 ----------------

def load_cases(path=CASES_PATH):
    cases = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"cases_tools.jsonl 第 {lineno} 行不是合法 JSON：{e}")
    return cases


def validate(cases, retriever):
    files = {c["file"] for c in retriever.chunks}
    sections = {(c["file"], c["section"]) for c in retriever.chunks}
    problems, seen_ids = [], set()

    for c in cases:
        cid = c.get("id", "?")
        if cid in seen_ids:
            problems.append(f"[{cid}] id 重复")
        seen_ids.add(cid)

        for key in ("id", "question", "should_refuse", "expect_tools"):
            if key not in c:
                problems.append(f"[{cid}] 缺字段 {key}")

        for t in c.get("expect_tools") or []:
            if t not in TOOL_NAMES:
                problems.append(f"[{cid}] expect_tools 里有不存在的工具：{t}")

        if c.get("should_refuse"):
            if c.get("expect_files") or c.get("facts"):
                problems.append(f"[{cid}] 负样本不该有 expect_files / facts")
            continue

        if not c.get("facts"):
            problems.append(f"[{cid}] 正例缺 facts，没法判对错")
        for f in c.get("expect_files") or []:
            if f not in files:
                problems.append(f"[{cid}] 文件不存在：{f}")
            for s in c.get("expect_sections") or []:
                if (f, s) not in sections:
                    problems.append(f"[{cid}] 小节不存在：{f} / {s}")
    return problems


# ---------------- 单条判定 ----------------

def judge(case, r, err):
    """一条用例判对错。返回 (ok, 说明)。

    注意 error 分支在 should_refuse 之前：agent._fail 返回的结果也带 refused=True，
    如果不先拦下来，负样本遇到「模型超时」会被判成「该拒就拒」——系统崩了反而得分。
    """
    if err or r.get("error"):
        return False, f"异常 {err or r.get('reason', '')}"
    if case["should_refuse"]:
        return (r["refused"], "该拒就拒" if r["refused"] else "负样本被答了（编答案）")
    if r["refused"]:
        return False, "该答却拒了"
    if not metrics.facts_hit(r["answer"], case["facts"]):
        return False, f"事实没覆盖：期望 {case['facts']}"
    return True, ""


def tool_hit(case, used):
    """期望的工具是不是都调了。"""
    want = set(case.get("expect_tools") or [])
    return want.issubset(set(used)) if want else True


def dup_calls(steps):
    """同一 (工具, 参数) 被调了不止一次的次数，衡量模型有没有原地打转。"""
    seen, dup = set(), 0
    for s in steps:
        key = (s["tool"], json.dumps(s["args"], ensure_ascii=False, sort_keys=True))
        if key in seen:
            dup += 1
        seen.add(key)
    return dup


# ---------------- 跑两套系统 ----------------

def run_case(fn, case, retriever):
    t0 = time.perf_counter()
    try:
        r = fn(case["question"], retriever=retriever)
        err = ""
    except Exception as e:
        r = {"answer": "", "sources": [], "refused": True, "steps": [], "tool_calls": []}
        err = f"{type(e).__name__}"
    return r, err, time.perf_counter() - t0


def summarize(rows, with_tools=False):
    pos = [r for r in rows if not r["case"]["should_refuse"]]
    neg = [r for r in rows if r["case"]["should_refuse"]]
    answered = [r for r in pos if not r["refused"]]
    citations = [r["citation_precision"] for r in answered
                 if r["citation_precision"] is not None]
    steps = [len(r["tool_calls"]) for r in rows]

    out = {
        "用例数": len(rows),
        "准确率": metrics.rate(sum(r["ok"] for r in rows), len(rows)),
        "误答率": metrics.rate(sum(1 for r in neg if not r["refused"]), len(neg)),
        "误拒率": metrics.rate(sum(1 for r in pos if r["refused"]), len(pos)),
        "事实命中率": metrics.rate(
            sum(1 for r in answered if metrics.facts_hit(r["answer"], r["case"]["facts"])),
            len(answered)),
        "引用精确率": round(sum(citations) / len(citations), 3) if citations else None,
        "平均延迟(s)": round(sum(r["latency"] for r in rows) / len(rows), 2) if rows else 0,
        "调用异常数": sum(1 for r in rows if r["error"]),
    }
    if with_tools:
        out["工具命中率"] = metrics.rate(sum(1 for r in rows if r["tool_hit"]), len(rows))
        out["平均工具调用次数"] = round(sum(steps) / len(steps), 2) if steps else 0
        # 重复调用 = 原来的（工具,参数）又调了一遍，说明在原地打转
        total = sum(steps)
        out["重复调用率"] = metrics.rate(sum(r["dup_calls"] for r in rows), total)
        out["撞步数上限占比"] = metrics.rate(
            sum(1 for r in rows if r["stop"].startswith("走满")), len(rows))
    return out


def run_all(systems, cases, retriever):
    results = {}
    for name, fn in systems:
        rows = []
        print(f"\n===== {name} =====", file=sys.stderr)
        for i, c in enumerate(cases, 1):
            r, err, dt = run_case(fn, c, retriever)
            ok, why = judge(c, r, err)
            row = {
                "case": c, "answer": r["answer"], "refused": r["refused"],
                "error": err or (r.get("reason", "") if r.get("error") else ""), "ok": ok, "why": why, "latency": dt,
                "tool_calls": r.get("tool_calls") or [],
                "stop": r.get("stop", ""),
                "tool_hit": tool_hit(c, r.get("tool_calls") or []),
                "dup_calls": dup_calls(r.get("steps") or []),
                "citation_precision": metrics.citation_precision(r["sources"], c),
            }
            rows.append(row)
            print(f"  [{i}/{len(cases)}] {'OK  ' if ok else 'FAIL'} {c['id']} "
                  f"{dt:4.1f}s {len(row['tool_calls'])}call {why} {c['question'][:22]}",
                  file=sys.stderr)
        results[name] = rows
    return results


# ---------------- 报告 ----------------

def build_report(results, cases, tag):
    p = metrics.pct
    lines = [f"# 工具调用评测：{tag}", ""]
    lines.append(f"- 时间：{datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"- 用例：`evals/cases_tools.jsonl` 共 **{len(cases)}** 条"
                 f"（正例 {sum(1 for c in cases if not c['should_refuse'])}"
                 f" / 负例 {sum(1 for c in cases if c['should_refuse'])}）")
    lines.append(f"- 模型：qwen2.5:3b @ ollama，temperature 0.2")
    lines.append(f"- 工具循环上限：MAX_STEPS={agent.MAX_STEPS}，"
                 f"calc 预算={agent.CALC_BUDGET}")
    lines.append("")

    # 1. 两套系统对照
    lines += ["## 1. 单轮 RAG vs 工具循环", ""]
    names = list(results)
    headers = ["系统", "准确率", "误答率", "误拒率", "事实命中率", "引用精确率",
               "平均延迟", "平均工具调用"]
    rows = []
    for name in names:
        s = summarize(results[name], with_tools=(name == "工具循环"))
        rows.append([name, p(s["准确率"]), p(s["误答率"]), p(s["误拒率"]),
                     p(s["事实命中率"]),
                     p(s["引用精确率"]) if s["引用精确率"] is not None else "—",
                     f"{s['平均延迟(s)']}s",
                     s.get("平均工具调用次数", "—")])
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")

    # 2. 工具循环自己的运行指标
    if "工具循环" in results:
        s = summarize(results["工具循环"], with_tools=True)
        lines += ["## 2. 工具循环跑得健不健康", ""]
        lines.append(f"- 工具命中率 **{p(s['工具命中率'])}**"
                     f"（用例标的 expect_tools 是否都调到了）")
        lines.append(f"- 重复调用率 **{p(s['重复调用率'])}**（同一工具+同一参数被调两次的比例）")
        lines.append(f"- 撞 {agent.MAX_STEPS} 步上限占比 **{p(s['撞步数上限占比'])}**"
                     f"（撞上限本身不一定是坏事，说明这一步都用在查资料上）")
        lines.append(f"- 平均工具调用 **{s['平均工具调用次数']}** 次/题")
        lines.append("")

        # 停止原因分布
        dist = {}
        for r in results["工具循环"]:
            dist[r["stop"] or "未知"] = dist.get(r["stop"] or "未知", 0) + 1
        lines += ["### 停止原因分布", ""]
        lines.append("\n".join(f"- {k}：{v} 条"
                               for k, v in sorted(dist.items(), key=lambda x: -x[1])))
        lines.append("")

    # 3. 逐条明细
    lines += ["## 3. 逐条结果", ""]
    for name in names:
        lines += [f"### {name}", ""]
        lines.append("| id | 判定 | 工具 | 步数 | 怎么停的 | 问题 | 答 |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in results[name]:
            ans = " ".join(r["answer"].split())[:60] or "（空）"
            lines.append(f"| {r['case']['id']} | {'✅' if r['ok'] else '❌' + r['why']} | "
                         f"{','.join(r['tool_calls']) or '—'} | {len(r['tool_calls'])} | "
                         f"{r['stop'] or '—'} | {r['case']['question']} | {ans} |")
        lines.append("")

    # 4. 失败清单
    fails = []
    for name in names:
        fails += [(name, r) for r in results[name] if not r["ok"]]
    lines += ["## 4. 失败清单", ""]
    if not fails:
        lines.append("本轮没有失败。")
    else:
        for name, r in fails:
            lines.append(f"- **{r['case']['id']}**（{name}）：{r['why']}；"
                         f"问「{r['case']['question']}」，答「{' '.join(r['answer'].split())[:80]}」")
    lines.append("")
    return "\n".join(lines)


# ---------------- 入口 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="只跑前 N 条")
    ap.add_argument("--tag", default="", help="快照名，不给就用时间")
    ap.add_argument("--validate", action="store_true", help="只校验标注")
    ap.add_argument("--only", choices=["agent", "rag"], help="只跑一套系统")
    ap.add_argument("--cases", default=str(CASES_PATH), help="换一份用例文件")
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")

    cases = load_cases(Path(args.cases))
    retriever = rag_lite.Retriever()

    problems = validate(cases, retriever)
    if problems:
        print(f"标注校验发现 {len(problems)} 个问题：", file=sys.stderr)
        for p in problems:
            print("  - " + p, file=sys.stderr)
        if args.validate:
            raise SystemExit(1)
    elif args.validate:
        print(f"标注校验通过，{len(cases)} 条用例。")
        return

    if args.limit:
        cases = cases[: args.limit]

    systems = []
    if args.only != "agent":
        systems.append(("单轮 RAG", rag_lite.answer))
    if args.only != "rag":
        systems.append(("工具循环", agent.answer))

    results = run_all(systems, cases, retriever)

    # 终端摘要
    print("\n" + "=" * 60)
    for name in results:
        s = summarize(results[name], with_tools=(name == "工具循环"))
        print(f"\n【{name}】")
        for k, v in s.items():
            if isinstance(v, float) and k not in ("平均延迟(s)", "平均工具调用次数"):
                print(f"  {k}: {metrics.pct(v)}")
            else:
                print(f"  {k}: {v}")

    tag = args.tag or datetime.now().strftime("%m%d-%H%M")
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"tools-{tag}.md"
    out.write_text(build_report(results, cases, tag), encoding="utf-8")
    print(f"\n报告已写入 {out}")


if __name__ == "__main__":
    main()
