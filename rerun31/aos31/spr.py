"""8단계. 성·연령 표준화 유병비(SPR, 간접표준화)와 정확 신뢰구간.

  SPR = O / E
  O = 모델 표본에서 '해당'으로 답한 수
  E = Σ_i r(sex_i, ageband_i)   (모델 표본의 각 페르소나에 사람 조사의 성·연령별 유병률을 적용)
  95% CI = Poisson 정확구간 (Garwood):  [χ²(0.025; 2O)/2,  χ²(0.975; 2O+2)/2] / E

기준 유병률 두 가지
  1) strata  : 사람 조사 원자료에서 만든 성×13개 연령대 유병률 CSV (outcome, sex, age_band, rate)
               → 논문과 같은 SPR. rates_from_microdata()로 만든다.
  2) crude   : 원자료가 없을 때 논문 표의 전체 유병률 하나를 모든 사람에게 적용
               → '조유병비'. 표본 연령 구성이 사람 조사와 다르면 논문 SPR과 어긋난다.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import DATA

BANDS = ["19-24"] + [f"{a}-{a+4}" for a in range(25, 80, 5)] + ["80+"]   # 13개


def age_band(age) -> str | None:
    try:
        a = int(age)
    except (TypeError, ValueError):
        return None
    if a < 19:
        return None
    if a <= 24:
        return "19-24"
    if a >= 80:
        return "80+"
    lo = 25 + ((a - 25) // 5) * 5
    return f"{lo}-{lo+4}"


def norm_sex(s) -> str | None:
    s = str(s).strip().lower()
    if s in ("남자", "남", "남성", "male", "m", "1"):
        return "M"
    if s in ("여자", "여", "여성", "female", "f", "2"):
        return "F"
    return None


def exact_ci(o: int, e: float, alpha: float = 0.05) -> tuple[float, float]:
    if e <= 0:
        return (np.nan, np.nan)
    lo = 0.0 if o == 0 else chi2.ppf(alpha / 2, 2 * o) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * o + 2) / 2
    return lo / e, hi / e


def rates_from_microdata(df: pd.DataFrame, outcome: str, sex: str = "sex", age: str = "age",
                         weight: str | None = None) -> pd.DataFrame:
    """사람 조사 원자료 → 성×연령대 가중 유병률. outcome 열은 0/1, 결측은 제외."""
    d = df[[outcome, sex, age] + ([weight] if weight else [])].dropna(subset=[outcome])
    d = d.assign(sex_=d[sex].map(norm_sex), band=d[age].map(age_band),
                 w=d[weight] if weight else 1.0).dropna(subset=["sex_", "band"])
    g = d.groupby(["sex_", "band"]).apply(lambda x: np.average(x[outcome], weights=x["w"]),
                                          include_groups=False)
    return g.rename("rate").reset_index().rename(columns={"sex_": "sex", "band": "age_band"}) \
            .assign(outcome=outcome)[["outcome", "sex", "age_band", "rate"]]


def load_reference(strata_csv: Path | None = None, paper_csv: Path = DATA / "paper_reference.csv"):
    paper = pd.read_csv(paper_csv)
    crude = paper.dropna(subset=["human_pct"]).drop_duplicates("outcome") \
                 .set_index("outcome")["human_pct"].div(100).to_dict()
    strata = pd.read_csv(strata_csv) if strata_csv else None
    return paper, crude, strata


def spr_one(df: pd.DataFrame, outcome: str, crude: dict, strata: pd.DataFrame | None) -> dict:
    d = df.dropna(subset=[outcome])
    n, o = len(d), int(d[outcome].sum())
    res = {"outcome": outcome, "n": n, "observed": o, "pct": 100 * o / n if n else np.nan}
    if strata is not None and outcome in set(strata["outcome"]):
        lut = strata[strata.outcome == outcome].set_index(["sex", "age_band"])["rate"].to_dict()
        keys = list(zip(d["sex"].map(norm_sex), d["age"].map(age_band)))
        miss = sum(k not in lut for k in keys)
        e = float(sum(lut.get(k, 0.0) for k in keys))
        res.update(method="SPR", expected=e, strata_missing=miss)
    elif outcome in crude:
        e = n * crude[outcome]
        res.update(method="crude", expected=e, strata_missing=0)
    else:
        res.update(method="none", expected=np.nan, strata_missing=0)
        return res | {"spr": np.nan, "lo": np.nan, "hi": np.nan}
    lo, hi = exact_ci(o, e)
    return res | {"spr": o / e if e else np.nan, "lo": lo, "hi": hi}


def spr_table(scored: pd.DataFrame, outcomes: list[str], strata_csv: Path | None = None,
              by: tuple[str, ...] = ("model", "condition", "order", "temperature")) -> pd.DataFrame:
    _, crude, strata = load_reference(strata_csv)
    rows = []
    for keys, g in scored.groupby(list(by), dropna=False):
        meta = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        for oc in outcomes:
            rows.append(meta | spr_one(g, oc, crude, strata))
    return pd.DataFrame(rows)


def compare_with_paper(tab: pd.DataFrame, paper_model: str = "llama-3.3-70b") -> pd.DataFrame:
    """우리 결과와 논문 표를 나란히. paper_spr_in_ci = 논문 SPR이 우리 95% CI 안에 드는지."""
    paper, _, _ = load_reference()
    p = paper[paper.model == paper_model][["outcome", "label", "human_pct", "model_pct",
                                          "spr", "spr_lo", "spr_hi"]]
    p = p.rename(columns={"model_pct": "paper_pct", "spr": "paper_spr",
                          "spr_lo": "paper_lo", "spr_hi": "paper_hi"})
    m = tab.merge(p, on="outcome", how="left")
    m["paper_spr_in_ci"] = (m["paper_spr"] >= m["lo"]) & (m["paper_spr"] <= m["hi"])
    return m
