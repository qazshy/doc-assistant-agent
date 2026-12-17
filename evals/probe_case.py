"""只跑指定的几条工具用例，用来快速确认 prompt 改动有没有生效。

用法：python evals/probe_case.py t10 t11 （不带参数默认跑 t14 t10 t11）
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import agent
import rag_lite

ids = sys.argv[1:] or ["t14", "t10", "t11"]

cases = {}
for line in (HERE / "cases_tools.jsonl").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line:
        import json
        c = json.loads(line)
        cases[c["id"]] = c

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

r_ = rag_lite.Retriever()
for cid in ids:
    c = cases[cid]
    r = agent.answer(c["question"], retriever=r_)
    print(f"[{cid}] 拒答={r['refused']} 工具={r['tool_calls']} 停={r['stop']}")
    print("  Q:", c["question"])
    print("  A:", " ".join(r["answer"].split())[:120])
    print("  期望 facts:", c.get("facts") or "（负样本，应拒答）")
    print()
