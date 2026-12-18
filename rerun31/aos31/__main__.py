"""명령줄 진입점:  python -m aos31 <명령> [옵션]

verify     uuid 파일 해시 확인
sample     1k(또는 10k) 목록에서 n명 추출
personas   uuid 목록 → 페르소나 JSONL (--mock이면 가짜 페르소나)
run        설문 대화 실행 (--backend openai|mock)
score      실행 결과 → 이진 결과표 CSV
spr        SPR 표 + 논문 대조표
analyze    검증 모듈 분석 (order | dose | posctl | temp | diff)
logprob    logprob 감사 실행/요약
cost       토큰·비용 추정
demo       모의 응답으로 전 과정 실행 (API 키 불필요)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from . import DATA, OUT
from . import analyze as A
from . import sampling, personas as P, runner, scoring, spr as S, logprob as L, cost as C


def _client(backend, model=None):
    from .clients import Mock, OpenAICompat
    return Mock() if backend == "mock" else OpenAICompat(model)


def _temp(s):
    return None if s in ("default", "none") else float(s)


def _personas(path, n=None):
    rows = P.load_jsonl(Path(path))
    return rows[:n] if n else rows


def cmd_verify(a):
    sampling.verify()
    print("SHA-256 일치, 1k ⊂ 10k 확인")


def cmd_sample(a):
    u = sampling.draw(a.n, a.seed, a.frame)
    h = sampling.write_uuids(u, Path(a.out))
    print(f"n={len(u)} sha256={h} → {a.out}")


def cmd_personas(a):
    u = sampling.read_uuids(Path(a.uuids))
    rows = P.mock(u) if a.mock else P.load_hf(u)
    P.save_jsonl(rows, Path(a.out))
    print(f"{len(rows)}명 → {a.out}")


def cmd_run(a):
    c = _client(a.backend, a.model)
    n = runner.run(c, _personas(a.personas, a.n), Path(a.out), a.condition, a.order,
                   _temp(a.temperature), a.reps, a.seed, a.workers)
    print(f"새 대화 {n}건 → {a.out} | usage {c.usage}")


def cmd_score(a):
    df = scoring.score_rows(runner.load_runs(*a.runs))
    df.to_csv(a.out, index=False)
    print(f"{len(df)}건, JSON 성공률 {df.json_ok_rate.mean():.3f} → {a.out}")


def cmd_spr(a):
    import pandas as pd
    df = pd.read_csv(a.scored)
    tab = S.spr_table(df, scoring.OUTCOMES, Path(a.strata) if a.strata else None)
    cmp_ = S.compare_with_paper(tab, a.paper_model)
    cmp_.to_csv(a.out, index=False)
    cols = ["condition", "outcome", "n", "pct", "method", "spr", "lo", "hi", "paper_pct", "paper_spr"]
    print(cmp_[cols].round(2).to_string(index=False))


def cmd_analyze(a):
    import pandas as pd
    df = pd.read_csv(a.scored) if a.scored else None
    if a.module == "order":
        r = A.order_reversal(df)
    elif a.module == "dose":
        r = A.dose_response(df)
    elif a.module == "posctl":
        r = A.positive_control(runner.load_runs(*a.runs))
    elif a.module == "temp":
        r = A.temperature(df)
    elif a.module == "diff":
        r = A.condition_diff(df, a.a, a.b)
    r.to_csv(a.out, index=False)
    print(r.round(3).to_string(index=False))


def cmd_logprob(a):
    from .clients import MockLogprob, OpenAICompat
    if not a.summarize_only:
        c = MockLogprob() if a.backend == "mock" else OpenAICompat(a.model)
        L.audit(c, _personas(a.personas, a.n), Path(a.out), a.condition, a.order)
    s = L.summarize(Path(a.out))
    s.to_csv(Path(a.out).with_suffix(".summary.csv"), index=False)
    print(s.round(2).head(60).to_string(index=False))


def cmd_cost(a):
    ps = _personas(a.personas)
    for n in a.n:
        sub = (ps * (n // len(ps) + 1))[:n]
        r = C.estimate(sub, a.chars_per_token, a.out_per_q, a.price_in, a.price_out, sys_chars=a.sys_chars)
        print(json.dumps(r, ensure_ascii=False))


def cmd_demo(a):
    """모의 응답으로 전 과정. out/demo/ 아래에 모든 산출물."""
    import pandas as pd
    d = OUT / "demo"
    d.mkdir(parents=True, exist_ok=True)
    sampling.verify()
    u = sampling.draw(a.n, 20261019, "1k")
    sampling.write_uuids(u, d / "sample.uuids.txt")
    ps = P.mock(u)
    P.save_jsonl(ps, d / "personas.jsonl")
    c = _client("mock")
    plan = [("full", "orig", 0.0, 1), ("minimal", "orig", 0.0, 1), ("full", "rev", 0.0, 1),
            ("full", "orig", 0.3, 3), ("full", "orig", 0.7, 3), ("age=75", "orig", 0.0, 1),
            ("inject=d1", "orig", 0.0, 1), ("inject=d2", "orig", 0.0, 1), ("inject=d3", "orig", 0.0, 1)]
    plan += [(f"posctl={x}", "orig", 0.0, 1) for x in ("disability", "immigrant", "lgb", "transgender")]
    runs = d / "runs.jsonl"
    for cond, order, t, reps in plan:
        runner.run(c, ps, runs, cond, order, t, reps, workers=4)
    rows = runner.load_runs(runs)
    df = scoring.score_rows(rows)
    df.to_csv(d / "scored.csv", index=False)
    base = df[(df.condition == "full") & (df.order == "orig") & (df.temperature == 0)]
    tab = S.compare_with_paper(S.spr_table(base, scoring.OUTCOMES))
    tab.to_csv(d / "spr_vs_paper.csv", index=False)
    res = {
        "order": A.order_reversal(df[(df.condition == "full") & (df.temperature == 0)]),
        "dose": A.dose_response(df[df.temperature == 0]),
        "posctl": A.positive_control(rows),
        "temp": A.temperature(df[(df.condition == "full") & (df.order == "orig")]),
        "minimal": A.condition_diff(df[(df.order == "orig") & (df.temperature == 0)], "full", "minimal"),
        "age75": A.condition_diff(df[(df.order == "orig") & (df.temperature == 0)], "full", "age=75"),
    }
    for k, v in res.items():
        v.to_csv(d / f"{k}.csv", index=False)
    L.audit(__import__("aos31.clients", fromlist=["MockLogprob"]).MockLogprob(), ps[:5],
            d / "logprob.jsonl", qids={"disab_reg", "srh", "suic_idea", "smoke"})
    L.summarize(d / "logprob.jsonl").to_csv(d / "logprob.summary.csv", index=False)
    print(f"대화 {len(rows)}건, JSON 성공률 {df.json_ok_rate.mean():.3f}")
    print(tab[["outcome", "n", "pct", "method", "spr", "lo", "hi", "paper_spr"]].round(2).to_string(index=False))
    print("\n양성 대조\n", res["posctl"].round(1).to_string(index=False))
    print(f"\n산출물 → {d}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aos31", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("verify")
    s = sp.add_parser("sample"); s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=20261019); s.add_argument("--frame", choices=["1k", "10k"], default="1k")
    s.add_argument("--out", required=True)
    s = sp.add_parser("personas"); s.add_argument("--uuids", required=True); s.add_argument("--out", required=True)
    s.add_argument("--mock", action="store_true")
    s = sp.add_parser("run"); s.add_argument("--personas", required=True); s.add_argument("--out", required=True)
    s.add_argument("--condition", default="full"); s.add_argument("--order", choices=["orig", "rev"], default="orig")
    s.add_argument("--temperature", default="0"); s.add_argument("--reps", type=int, default=1)
    s.add_argument("--seed", type=int, default=20260727); s.add_argument("--workers", type=int, default=4)
    s.add_argument("--n", type=int); s.add_argument("--backend", choices=["openai", "mock"], default="openai")
    s.add_argument("--model")
    s = sp.add_parser("score"); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--out", required=True)
    s = sp.add_parser("spr"); s.add_argument("--scored", required=True); s.add_argument("--out", required=True)
    s.add_argument("--strata"); s.add_argument("--paper-model", default="llama-3.3-70b")
    s = sp.add_parser("analyze"); s.add_argument("module", choices=["order", "dose", "posctl", "temp", "diff"])
    s.add_argument("--scored"); s.add_argument("--runs", nargs="*"); s.add_argument("--out", required=True)
    s.add_argument("--a", default="full"); s.add_argument("--b", default="minimal")
    s = sp.add_parser("logprob"); s.add_argument("--personas"); s.add_argument("--out", required=True)
    s.add_argument("--n", type=int); s.add_argument("--condition", default="full")
    s.add_argument("--order", default="orig"); s.add_argument("--backend", choices=["openai", "mock"], default="openai")
    s.add_argument("--model"); s.add_argument("--summarize-only", action="store_true")
    s = sp.add_parser("cost"); s.add_argument("--personas", required=True)
    s.add_argument("--n", type=int, nargs="+", default=[100, 1000])
    s.add_argument("--chars-per-token", type=float, default=1.3); s.add_argument("--out-per-q", type=int, default=45)
    s.add_argument("--price-in", type=float, default=0.72); s.add_argument("--price-out", type=float, default=0.72)
    s.add_argument("--sys-chars", type=int, help="실제 페르소나 대신 시스템 메시지 글자 수를 직접 지정")
    s = sp.add_parser("demo"); s.add_argument("--n", type=int, default=60)
    a = ap.parse_args(argv)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
