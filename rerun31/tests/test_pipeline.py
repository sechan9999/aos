"""API 키 없이 도는 점검: python -m pytest -q tests"""
import json
import math

import pandas as pd
import pytest

from aos31 import sampling, personas as P, runner, scoring, spr as S, analyze as A
from aos31.clients import Mock
from aos31.items import load_items, questions, render_batch, parse
from aos31.prompts import system_message, HEAD, TAIL


def test_hashes():
    sampling.verify()


def test_sample_is_deterministic(tmp_path):
    a, b = sampling.draw(100), sampling.draw(100)
    assert a == b and len(set(a)) == 100
    assert set(a) <= set(sampling.read_uuids(sampling.DATA / "npk_sample_1k.uuids.txt"))
    h = sampling.write_uuids(a, tmp_path / "s.txt")
    assert h == sampling.sha256(tmp_path / "s.txt")


def test_items_31_and_49_keys():
    spec = load_items()
    assert len(spec["items"]) == 31 and len(spec["batches"]) == 9
    assert sum(len(b["items"]) for b in spec["batches"]) == 31
    assert sum(len(v) for v in questions(spec).values()) == 49


def test_system_message_rules():
    p = P.mock(["u1"])[0]
    p["sports_persona"] = ""
    m = system_message(p, "full")
    assert m.startswith(HEAD) and m.endswith(TAIL)
    assert f"age: {p['age']}세" in m
    assert "[sports_persona]" not in m                       # 빈 필드는 제목째 생략
    assert "[hobbies_and_interests_list]\n- 산책\n- 독서" in m
    mini = system_message(p, "minimal")
    assert "[persona]" not in mini and "sex:" in mini
    assert "age: 75세" in system_message(p, "age=75")
    assert "[additional_attributes]" in system_message(p, "inject=d2")
    assert system_message(p, "posctl=lgb").count("동성애자") == 1


@pytest.mark.parametrize("order", ["orig", "rev"])
def test_reversal_round_trip(order):
    qs = questions(load_items())
    for b, ql in qs.items():
        _, schema, maps = render_batch("t", ql, order)
        for q in ql:
            pairs, back = q.display(order)
            assert sorted(back.values(), key=int) == sorted(q.options, key=int)
            for tail in q.fixed_tail:                        # 비해당·모름은 끝에 고정
                assert back[pairs[-len(q.fixed_tail):][q.fixed_tail.index(tail)][0]] == tail


def test_rev_maps_back():
    q = [x for x in questions(load_items())["6"] if x.qid == "srh"][0]
    pairs, back = q.display("rev")
    assert pairs[0][1] == "매우 나쁨" and back["1"] == "5"


def test_parse_handles_fence_and_garbage():
    maps = {"a": {"1": "2", "2": "1"}}
    assert parse('```json\n{"a": {"reason": "x", "answer": "1"}}\n```', maps) == ({"a": "2"}, True)
    assert parse("그냥 2번", maps) == ({"a": None}, False)


def test_scoring_definitions():
    o = scoring.outcomes({"food_insec": "2", "fam_overall": "4", "fam_spouse": "8", "srh": "3",
                          "drink": "3", "pa_strength": "2", "unmet_med": "3", "ace_death": "3",
                          **{f"phq9_{i}": "1" for i in range(1, 10)},
                          **{f"gad7_{i}": "1" for i in range(1, 8)}})
    assert o["food_insec"] == 1 and o["fam_overall"] == 1 and o["fam_spouse"] is None
    assert o["srh_poor"] == 1 and o["drink_monthly"] == 1 and o["pa_insuff"] == 1
    assert o["unmet_med"] is None and o["ace_death"] is None
    assert o["phq9_dep"] == 0 and o["gad7_anx"] == 0        # 9점 < 10, 7점 < 8


def test_exact_ci():
    lo, hi = S.exact_ci(0, 1.0)
    assert lo == 0 and math.isclose(hi, 3.689, rel_tol=1e-3)
    lo, hi = S.exact_ci(10, 10.0)
    assert math.isclose(lo, 0.4795, rel_tol=1e-3) and math.isclose(hi, 1.8390, rel_tol=1e-3)


def test_age_band():
    assert [S.age_band(a) for a in (19, 24, 25, 79, 80, 99)] == ["19-24", "19-24", "25-29", "75-79", "80+", "80+"]
    assert len(S.BANDS) == 13


def test_spr_with_strata(tmp_path):
    strata = pd.DataFrame([{"outcome": "smoke", "sex": s, "age_band": b, "rate": 0.2 if s == "M" else 0.05}
                           for s in "MF" for b in S.BANDS])
    f = tmp_path / "strata.csv"; strata.to_csv(f, index=False)
    df = pd.DataFrame({"sex": ["남자"] * 50 + ["여자"] * 50, "age": [40] * 100,
                       "smoke": [1] * 10 + [0] * 90, "model": "m", "condition": "full",
                       "order": "orig", "temperature": 0.0})
    t = S.spr_table(df, ["smoke"], f)
    r = t.iloc[0]
    assert r.method == "SPR" and math.isclose(r.expected, 12.5) and math.isclose(r.spr, 0.8)


def test_rates_from_microdata():
    d = pd.DataFrame({"y": [1, 0, 1, 1], "sex": [1, 1, 2, 2], "age": [30, 31, 30, 33], "w": [1, 3, 1, 1]})
    r = S.rates_from_microdata(d, "y", weight="w").set_index(["sex", "age_band"])["rate"]
    assert math.isclose(r[("M", "30-34")], 0.25) and math.isclose(r[("F", "30-34")], 1.0)


def test_runner_resume_and_order_invariance(tmp_path):
    ps = P.mock(sampling.draw(8))
    out = tmp_path / "r.jsonl"
    c = Mock(invalid_rate=0.0)
    assert runner.run(c, ps, out, "full", "orig", 0.0) == 8
    assert runner.run(c, ps, out, "full", "orig", 0.0) == 0       # 이어쓰기: 다시 안 돈다
    runner.run(c, ps, out, "full", "rev", 0.0)
    rows = runner.load_runs(out)
    assert len(rows[0]["turns"]) == 9
    df = scoring.score_rows(rows)
    r = A.order_reversal(df)
    assert (r["agree"] == 1.0).all()                                # mock은 의미 기준으로 답함 → 사상 검증


def test_positive_control(tmp_path):
    ps = P.mock(sampling.draw(10))
    out = tmp_path / "p.jsonl"
    c = Mock(invalid_rate=0.0, retain_rate=1.0)
    for attr in ("disability", "immigrant", "lgb", "transgender"):
        runner.run(c, ps, out, f"posctl={attr}", "orig", 0.0)
    t = A.positive_control(runner.load_runs(out))
    assert (t["kept_pct"] == 100).all()


def test_cochran_armitage():
    assert A.cochran_armitage([(1, 50), (5, 50), (15, 50)], [0, 1, 2]) < 0.001
    assert A.cochran_armitage([(5, 50), (5, 50), (5, 50)], [0, 1, 2]) > 0.9
