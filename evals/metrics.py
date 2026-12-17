"""评测指标。只做纯计算，不碰检索、不碰模型，方便单独单测。

指标分两组：
  检索层（不需要模型）：recall@k、MRR、闸一误拒率、闸一漏放率、可分阈值
  端到端（需要模型）：事实命中率、误答率、误拒率、引用精确率
"""

from statistics import mean, median


# ---------------- 小工具 ----------------

def rate(numerator, denominator, digits=3):
    """安全的比例，分母为 0 时返回 0.0 而不是抛异常。"""
    if not denominator:
        return 0.0
    return round(numerator / denominator, digits)


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


# ---------------- 检索层 ----------------

def gold_rank(hits, case):
    """期望出处在这批检索结果里排第几（1 起）。没命中返回 None。

    判定要求「同一块」同时满足文件和小节，避免「同文档别的节」被算成命中。
    """
    want_files = set(case.get("expect_files") or [])
    want_sections = set(case.get("expect_sections") or [])
    for i, h in enumerate(hits, start=1):
        if h["file"] in want_files and (not want_sections or h["section"] in want_sections):
            return i
    return None


def recall_at_k(ranks, k):
    """ranks 是正例的 rank 列表（None 表示未命中）。"""
    return rate(sum(1 for r in ranks if r is not None and r <= k), len(ranks))


def mrr(ranks):
    return round(mean([1.0 / r if r else 0.0 for r in ranks]), 3) if ranks else 0.0


def threshold_sweep(pos_scores, neg_scores):
    """找闸一（纯靠检索分数拒答）的最佳阈值。

    阈值越高越保守：正例被误拒的风险上升，负例漏放减少。
    返回字典，其中「正」= 该进模型（正例）。
    """
    if not pos_scores or not neg_scores:
        return None
    best = None
    for t in sorted(set(pos_scores + neg_scores)):
        tp = sum(1 for s in pos_scores if s >= t)      # 放过正例
        fp = sum(1 for s in neg_scores if s >= t)      # 漏放负例
        if tp + fp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / len(pos_scores)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if best is None or f1 > best["f1"]:
            best = {
                "阈值": round(t, 2),
                "f1": round(f1, 3),
                "放过正例": round(recall, 3),
                "挡住负例": round(1 - fp / len(neg_scores), 3),
            }
    return best


def gate_stats(pos_scores, neg_scores, min_score):
    """当前阈值下两道闸各自的实际表现。"""
    return {
        # 正例被规则闸挡掉 = 本来能答却拒了，直接损伤体验
        "误拒率": rate(sum(1 for s in pos_scores if s < min_score), len(pos_scores)),
        # 负例被规则闸放过去 = 得靠模型兜底，模型一松就变编答案
        "漏放率": rate(sum(1 for s in neg_scores if s >= min_score), len(neg_scores)),
        "正例最高分中位数": round(median(pos_scores), 2) if pos_scores else 0.0,
        "负例最高分中位数": round(median(neg_scores), 2) if neg_scores else 0.0,
    }


# ---------------- 端到端 ----------------

def facts_hit(answer, facts):
    """答案是否覆盖了全部期望事实。facts 为空视为通过。

    比对前把空白全部去掉：标注写「2 年」、模型写「2年」，这是排版差异不是答错，
    不归一化的话会把正确答案批量判成错的（第一版评测就踩了这个坑）。
    """
    if not facts:
        return True
    flat = "".join(answer.split())
    return all("".join(f.split()) in flat for f in facts)


def citation_precision(sources, case):
    """返回的出处在期望列表里的占比。

    `sources` 是 rag_lite.attribute_sources 事后按词面重合度筛出来的
    「答案真的用到的那几块」，不是 top-k 全量。所以这个数现在有独立信息量：
    它低就说明回填挑错了块（同义改写多、或几块原文高度相似时会发生）。
    """
    if not sources:
        return None
    want_files = set(case.get("expect_files") or [])
    want_sections = set(case.get("expect_sections") or [])
    good = sum(1 for s in sources
               if s["file"] in want_files
               and (not want_sections or s["section"] in want_sections))
    return rate(good, len(sources))
