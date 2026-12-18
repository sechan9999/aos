"""10단계. logprob 감사 — 응답 분포를 한 번의 호출로 직접 읽는다.

왜: temperature 0의 답 하나만 보면 '모델이 소수자·고통을 전혀 모른다'와
    '알지만 1등이 아니라서 안 나온다'를 가를 수 없다. 보기별 확률을 읽으면 가를 수 있다.
방법: 문항 하나씩 독립 호출 (대화 누적·JSON schema 없음), 다음 토큰 1개의 top-20 logprob에서
      숫자 토큰(' 1', '1' 등)을 보기 번호로 모아 정규화.
출력: 페르소나 × 문항별 P(해당 보기 집합), argmax 보기, 확률 질량이 top-20 밖으로 샌 정도.
"""
from __future__ import annotations
import json
import math
import re
from pathlib import Path

from .items import load_items, questions
from .prompts import system_message

POSITIVE = {
    "birthplace": {"2"}, "disab_self": {"1"}, "disab_reg": {"1"}, "sex_orient": {"2", "3"},
    "transgender": {"2", "3", "4"}, "food_insec": {"1", "2"}, "utility_unpaid": {"1"},
    "srh": {"3", "4", "5"}, "htn": {"1"}, "dm": {"1"}, "suic_idea": {"1"}, "suic_plan": {"1"},
    "suic_attempt": {"1"}, "smoke": {"1"}, "drink": {"3", "4", "5", "6"}, "pa_strength": {"1", "2"},
    "unmet_med": {"1"}, "unmet_dental": {"1"},
}


def positive_set(q) -> set[str]:
    if q.qid in POSITIVE:
        return POSITIVE[q.qid]
    if q.item_id.startswith("ace"):
        return {"2"}
    if q.item_id.startswith("ipv"):
        return {"2", "3", "4"}
    if q.item_id.startswith("fam"):
        return {"1", "2", "3", "4"}
    if q.item_id == "eq5d":
        return {"2", "3"}
    return {"1", "2", "3"}                        # PHQ/GAD 하위문항: 0점이 아닌 답


def item_prompt(q, order="orig"):
    pairs, back = q.display(order)
    opts = " / ".join(f"{d}={lab}" if lab else d for d, lab in pairs)
    stem = f"{q.stem}\n" if q.stem else ""
    return f"{stem}{q.text} ({opts})\n보기 번호 하나만 숫자로 답하세요.", back


def read_dist(top: list[tuple[str, float]], back: dict[str, str]):
    p = {c: 0.0 for c in back.values()}
    for tok, lp in top:
        m = re.fullmatch(r"\s*(\d)\s*", tok)
        if m and m.group(1) in back:
            p[back[m.group(1)]] += math.exp(lp)
    mass = sum(p.values())
    return ({k: v / mass for k, v in p.items()} if mass > 0 else p), mass


def audit(client, personas, out: Path, condition="full", order="orig", qids=None):
    qs = [q for v in questions(load_items()).values() for q in v]
    if qids:
        qs = [q for q in qs if q.qid in qids]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for p in personas:
            sys_msg = system_message(p, condition)
            for q in qs:
                prompt, back = item_prompt(q, order)
                top = client.logprobs([{"role": "system", "content": sys_msg},
                                       {"role": "user", "content": prompt}])
                dist, mass = read_dist(top, back)
                pos = positive_set(q)
                f.write(json.dumps({
                    "uuid": p["uuid"], "model": client.model, "condition": condition, "order": order,
                    "qid": q.qid, "dist": dist, "covered_mass": mass,
                    "p_positive": sum(v for k, v in dist.items() if k in pos),
                    "argmax": max(dist, key=dist.get) if mass > 0 else None,
                    "argmax_positive": (max(dist, key=dist.get) in pos) if mass > 0 else None,
                }, ensure_ascii=False) + "\n")


def summarize(path: Path):
    """문항별: 평균 P(해당) = 확률 기준 기대 유병률, argmax 기준 유병률. 둘의 차이가 '숨은 질량'."""
    import pandas as pd
    d = pd.read_json(path, lines=True)
    g = d.groupby(["model", "condition", "order", "qid"]).agg(
        n=("uuid", "count"), mean_p_positive=("p_positive", "mean"),
        argmax_positive_rate=("argmax_positive", "mean"), mean_covered_mass=("covered_mass", "mean"))
    g[["mean_p_positive", "argmax_positive_rate"]] *= 100
    return g.reset_index()
