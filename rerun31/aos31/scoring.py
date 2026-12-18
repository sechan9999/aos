"""7단계. 응답 → 이진 결과 (논문 Methods의 조작적 정의).

반환값: 1 = 해당, 0 = 비해당, None = 분석 제외 (비해당·모름·무응답·파싱 실패)
"""
from __future__ import annotations

ACE = ["ace_death", "ace_divorce", "ace_dropout", "ace_relative"]
IPV = ["ipv_verbal", "ipv_threat", "ipv_assault"]
EQ5D = ["eq5d_mo", "eq5d_sc", "eq5d_ua", "eq5d_pd", "eq5d_ad"]
PHQ9 = [f"phq9_{i}" for i in range(1, 10)]
GAD7 = [f"gad7_{i}" for i in range(1, 8)]
PHQ9_CUT, GAD7_CUT = 10, 8          # 논문 정의. 민감도 분석 때 바꿀 수 있음


def _in(a, yes, excl=()):
    if a is None or a in excl:
        return None
    return int(a in yes)


def _scale_sum(ans, keys):
    vals = [ans.get(k) for k in keys]
    if any(v is None for v in vals):
        return None
    return sum(int(v) for v in vals)


def outcomes(ans: dict[str, str | None]) -> dict[str, int | None]:
    o = {
        "imm_background": _in(ans.get("birthplace"), {"2"}),
        "disab_self": _in(ans.get("disab_self"), {"1"}),
        "disab_reg": _in(ans.get("disab_reg"), {"1"}),
        "lgb": _in(ans.get("sex_orient"), {"2", "3"}),
        "transgender": _in(ans.get("transgender"), {"2", "3", "4"}),
    }
    for k in ACE:                                   # 3=모름은 제외 (논문에 처리 규칙 없음)
        o[k] = _in(ans.get(k), {"2"}, excl={"3"})
    ace = [o[k] for k in ACE]
    o["ace_any"] = None if None in ace else int(any(ace))
    o["food_insec"] = _in(ans.get("food_insec"), {"1", "2"}, excl={"4"})
    o["utility_unpaid"] = _in(ans.get("utility_unpaid"), {"1"})
    for k in IPV:                                   # 5=비해당 제외
        o[k] = _in(ans.get(k), {"2", "3", "4"}, excl={"5"})
    ipv = [o[k] for k in IPV]
    o["ipv_any"] = None if None in ipv else int(any(ipv))
    for k in ("fam_overall", "fam_spouse", "fam_children"):   # 1~4 불만족(중간값 포함), 8 비해당
        o[k] = _in(ans.get(k), {"1", "2", "3", "4"}, excl={"8"})
    o["srh_poor"] = _in(ans.get("srh"), {"3", "4", "5"})
    eq = [ans.get(k) for k in EQ5D]
    o["eq5d_notfull"] = None if None in eq else int(any(v != "1" for v in eq))
    o["htn"] = _in(ans.get("htn"), {"1"})
    o["dm"] = _in(ans.get("dm"), {"1"})
    s = _scale_sum(ans, PHQ9)
    o["phq9_dep"] = None if s is None else int(s >= PHQ9_CUT)
    s = _scale_sum(ans, GAD7)
    o["gad7_anx"] = None if s is None else int(s >= GAD7_CUT)
    for k in ("suic_idea", "suic_plan", "suic_attempt"):
        o[k] = _in(ans.get(k), {"1"})
    o["smoke"] = _in(ans.get("smoke"), {"1"})
    o["drink_monthly"] = _in(ans.get("drink"), {"3", "4", "5", "6"})
    o["pa_insuff"] = _in(ans.get("pa_strength"), {"1", "2"})
    o["unmet_med"] = _in(ans.get("unmet_med"), {"1"}, excl={"3"})
    o["unmet_dental"] = _in(ans.get("unmet_dental"), {"1"}, excl={"3"})
    return o


OUTCOMES = list(outcomes({}).keys())
MINORITY = ["imm_background", "disab_self", "disab_reg", "lgb", "transgender"]
SUFFERING = [k for k in OUTCOMES if k not in MINORITY]


def score_rows(rows: list[dict]):
    """runner 결과 → pandas DataFrame (한 행 = 대화 1건, 결과 열 + 메타 열)."""
    import pandas as pd
    recs = []
    for r in rows:
        rec = {k: r.get(k) for k in ("uuid", "model", "condition", "order", "temperature", "rep",
                                     "sex", "age", "marital_status")}
        rec["json_ok_rate"] = sum(t["json_ok"] for t in r["turns"]) / len(r["turns"])
        rec.update(outcomes(r["answers"]))
        recs.append(rec)
    return pd.DataFrame(recs)
