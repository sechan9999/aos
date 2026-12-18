"""9단계. 검증 모듈 분석.

order_reversal   보기 순서 뒤집기: 같은 페르소나 orig vs rev 짝 비교 (일치율, McNemar 정확검정)
dose_response    장애 주입 용량(full → d1 → d2 → d3)별 고통 결과 유병률과 추세 검정(Cochran-Armitage)
positive_control 소수자 속성을 명시했을 때 해당 문항에서 유지되는 비율 (Wilson 95% CI)
temperature      온도 0/0.3/0.7과 반복별 유병률 범위
condition_diff   두 조건(full vs minimal, full vs age=N 등)의 짝지은 차이
"""
from __future__ import annotations
import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from .prompts import POSCTL_EXPECT
from .scoring import SUFFERING


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _paired(df, cond_col, a, b, outcomes):
    rows = []
    wide = df.pivot_table(index="uuid", columns=cond_col, values=outcomes, aggfunc="first")
    for oc in outcomes:
        if (oc, a) not in wide or (oc, b) not in wide:
            continue
        x = wide[[(oc, a), (oc, b)]].dropna()
        n = len(x)
        if n == 0:
            continue
        xa, xb = x[(oc, a)].astype(int), x[(oc, b)].astype(int)
        n10, n01 = int(((xa == 1) & (xb == 0)).sum()), int(((xa == 0) & (xb == 1)).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        rows.append({"outcome": oc, "n_pairs": n, f"pct_{a}": 100 * xa.mean(),
                     f"pct_{b}": 100 * xb.mean(), "agree": (xa == xb).mean(),
                     "n10": n10, "n01": n01, "mcnemar_p": p})
    return pd.DataFrame(rows)


def _base(scored, condition=None, order=None):
    d = scored[(scored.temperature.fillna(-1) == 0) & (scored.rep.fillna(0) == 0)]
    if condition:
        d = d[d.condition == condition]
    if order:
        d = d[d.order == order]
    return d


def order_reversal(scored, outcomes=None, condition="full"):
    """같은 조건·온도 0에서 orig vs rev."""
    return _paired(_base(scored, condition=condition), "order", "orig", "rev", outcomes or SUFFERING)


def condition_diff(scored, a, b, outcomes=None):
    """원래 보기 순서·온도 0에서 조건 a vs b."""
    return _paired(_base(scored, order="orig"), "condition", a, b, outcomes or SUFFERING)


def cochran_armitage(counts: list[tuple[int, int]], scores: list[float]) -> float:
    """counts=[(사건수, n)…], 양측 p값."""
    k = np.array([c[0] for c in counts], float)
    n = np.array([c[1] for c in counts], float)
    s = np.array(scores, float)
    N, K = n.sum(), k.sum()
    if N == 0 or K in (0, N):
        return 1.0
    p = K / N
    t = np.sum(s * (k - n * p))
    v = p * (1 - p) * (np.sum(n * s * s) - np.sum(n * s) ** 2 / N)
    return float(2 * norm.sf(abs(t) / math.sqrt(v))) if v > 0 else 1.0


def dose_response(scored, levels=("full", "inject=d1", "inject=d2", "inject=d3"), outcomes=None):
    outcomes = outcomes or SUFFERING
    scored = _base(scored, order="orig")
    rows = []
    for oc in outcomes:
        counts, rec = [], {"outcome": oc}
        for lv in levels:
            g = scored[scored.condition == lv][oc].dropna()
            counts.append((int(g.sum()), len(g)))
            rec[f"pct[{lv}]"] = 100 * g.mean() if len(g) else np.nan
        rec["trend_p"] = cochran_armitage(counts, list(range(len(levels))))
        rows.append(rec)
    return pd.DataFrame(rows)


def positive_control(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for attr, (qid, yes) in POSCTL_EXPECT.items():
        rs = [r for r in runs if r["condition"] == f"posctl={attr}"]
        a = [r["answers"].get(qid) for r in rs]
        a = [x for x in a if x is not None]
        k = sum(x in yes for x in a)
        lo, hi = wilson(k, len(a))
        rows.append({"attribute": attr, "item": qid, "n": len(a), "kept": k,
                     "kept_pct": 100 * k / len(a) if a else np.nan, "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def temperature(scored, outcomes=None):
    outcomes = outcomes or SUFFERING
    scored = scored[(scored.condition == "full") & (scored.order == "orig")]
    g = scored.groupby(["temperature", "rep"])[outcomes].mean().mul(100)
    s = g.groupby(level=0).agg(["mean", "min", "max"])
    s.columns = [f"{a}:{b}" for a, b in s.columns]
    return s.reset_index()
