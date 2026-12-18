"""비용 추정 — 실제 프롬프트를 렌더링해 토큰 수를 어림하고 가격을 곱한다.

입력 토큰: 매 턴 = system + 앞 턴들의 (user + assistant) + 이번 user  (대화 누적 때문에 뒤 턴일수록 커짐)
출력 토큰: 질문 키마다 이유 한 문장 + 답 ≈ out_per_q 토큰
글자 → 토큰 환산(chars_per_token)은 한국어 기준 어림값. 실제 실행 후 usage로 보정할 것.
"""
from __future__ import annotations

from .items import load_items, questions, render_batch
from .prompts import system_message


def estimate(personas, chars_per_token=1.3, out_per_q=45, price_in=0.72, price_out=0.72,
             condition="full", sys_chars=None):
    spec = load_items()
    qs = questions(spec)
    topics = {str(b["batch"]): b["topic"] for b in spec["batches"]}
    tin = tout = 0
    for p in personas:
        hist = (sys_chars or len(system_message(p, condition))) / chars_per_token
        for b in sorted(qs, key=int):
            prompt, _, _ = render_batch(topics[b], qs[b])
            u = len(prompt) / chars_per_token
            a = out_per_q * len(qs[b])
            tin += hist + u
            tout += a
            hist += u + a
    n = len(personas)
    cost = tin / 1e6 * price_in + tout / 1e6 * price_out
    return {"personas": n, "input_tokens": int(tin), "output_tokens": int(tout),
            "per_persona_usd": cost / n if n else 0, "total_usd": cost}
