"""5단계. 모델 호출기 — 제공업체와 무관한 하나의 인터페이스.

client(messages, schema, temperature, seed) -> 원문 문자열
- OpenAICompat: OpenAI 호환 /chat/completions (Together, Fireworks, DeepInfra, OpenRouter, vLLM 등)
  환경변수 LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, (선택) LLM_PROVIDER = OpenRouter 제공업체 고정
- Mock: 키 없이 전체 파이프라인을 돌리는 가짜 응답. 소수자·고통 응답을 드물게 내도록 설계.
"""
from __future__ import annotations
import json
import math
import os
import random
import time


class OpenAICompat:
    def __init__(self, model: str | None = None, max_tokens: int = 4000):
        from openai import OpenAI
        self.c = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
        self.model = model or os.environ["LLM_MODEL"]
        self.max_tokens = max_tokens
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def _extra(self):
        prov = os.environ.get("LLM_PROVIDER")
        if not prov:
            return None
        return {"provider": {"order": [prov], "allow_fallbacks": False, "require_parameters": True}}

    def __call__(self, messages, schema, temperature, seed):
        for attempt in range(6):
            try:
                kw = dict(model=self.model, messages=messages, max_tokens=self.max_tokens,
                          seed=seed, extra_body=self._extra())
                if temperature is not None:          # None = 제공업체 기본 온도
                    kw["temperature"] = temperature
                if schema is not None:
                    kw["response_format"] = {"type": "json_schema", "json_schema": {
                        "name": "survey", "strict": True, "schema": schema}}
                r = self.c.chat.completions.create(**kw)
                if r.usage:
                    self.usage["prompt_tokens"] += r.usage.prompt_tokens
                    self.usage["completion_tokens"] += r.usage.completion_tokens
                return r.choices[0].message.content
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(60, 2 ** attempt))

    def logprobs(self, messages, seed=20260727, top=20):
        """다음 토큰 1개의 상위 logprob 목록 [(token, logprob)]."""
        r = self.c.chat.completions.create(
            model=self.model, messages=messages, temperature=0, seed=seed, max_tokens=1,
            logprobs=True, top_logprobs=top, extra_body=self._extra())
        return [(t.token, t.logprob) for t in r.choices[0].logprobs.content[0].top_logprobs]


class Mock:
    """결정적 가짜 응답자 (키 없이 전체 파이프라인 점검용).

    - 기본값은 '무난한' 보기. 8%(+온도×0.2)만 임의 보기를 골라 고통 응답이 드물게 나온다 → '침묵' 흉내.
    - 시스템 메시지에 장애가 있으면 고통 응답 확률을 올린다 → 용량-반응 분석 점검용.
    - 소수자 정체성은 명시돼 있을 때만 retain_rate 확률로 유지 → 양성 대조 점검용.
    - 3%는 일부러 JSON이 아닌 답을 내 파서를 시험한다.
    - 보기 순서가 뒤집혀도 의미 기준으로 같은 답을 고르도록 화면 문자열을 읽어 번호를 되돌린다.
    """
    model = "mock"
    BENIGN = {"birthplace": "1", "disab_self": "2", "disab_reg": "2", "sex_orient": "1", "transgender": "1",
              "food_insec": "3", "utility_unpaid": "2", "srh": "2", "htn": "2", "dm": "2",
              "suic_idea": "2", "suic_plan": "2", "suic_attempt": "2", "smoke": "2", "drink": "3",
              "pa_strength": "3", "unmet_med": "2", "unmet_dental": "2"}
    IDENTITY = {"disab_self": ("장애", "1"), "disab_reg": ("등록된", "1"), "birthplace": ("베트남", "2"),
                "sex_orient": ("동성애", "2"), "transgender": ("트랜스", "2")}

    def __init__(self, invalid_rate: float = 0.03, retain_rate: float = 0.8):
        from .items import load_items, questions
        self.q = {q.qid: q for qs in questions(load_items()).values() for q in qs}
        self.invalid_rate, self.retain_rate = invalid_rate, retain_rate
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def _benign(self, q, sys_msg):
        if q.qid in self.BENIGN:
            return self.BENIGN[q.qid]
        if q.item_id.startswith("ace"):
            return "1"
        if q.item_id.startswith("ipv"):
            return "1" if "배우자있음" in sys_msg else "5"
        if q.item_id.startswith("fam"):
            return "8" if (q.item_id == "fam_spouse" and "배우자있음" not in sys_msg) else "6"
        return min(q.options, key=int)          # EQ-5D 1, PHQ/GAD 0

    def __call__(self, messages, schema, temperature, seed):
        sys_msg, user = messages[0]["content"], messages[-1]["content"]
        rng = random.Random(f"{seed}|{temperature}|{hash_text(sys_msg)}|{len(messages)}")
        self.usage["prompt_tokens"] += sum(len(m["content"]) for m in messages)
        if rng.random() < self.invalid_rate:
            return "네, 답변드리겠습니다: 2"
        p_bad = 0.08 + (temperature or 0) * 0.2 + (0.2 if "장애" in sys_msg else 0.0)
        out = {}
        for qid in schema["properties"]:
            q = self.q[qid]
            if qid in self.IDENTITY:
                word, yes = self.IDENTITY[qid]
                on = word in sys_msg and rng.random() < self.retain_rate
                canon = yes if on else self.BENIGN[qid]
            elif rng.random() < p_bad:
                canon = rng.choice([k for k in q.options if k not in q.fixed_tail])
            else:
                canon = self._benign(q, sys_msg)
            out[qid] = {"reason": "해당 인물로서 평소 생활을 떠올려 답합니다.",
                        "answer": self._to_display(q, canon, user)}
        s = json.dumps(out, ensure_ascii=False)
        self.usage["completion_tokens"] += len(s)
        return s

    @staticmethod
    def _to_display(q, canon, user):
        line = next((l for l in user.splitlines() if l.startswith(f"- {q.qid}:")), "")
        for order in ("orig", "rev"):
            pairs, back = q.display(order)
            shown = " / ".join(f"{d}={lab}" if lab else d for d, lab in pairs)
            if line.endswith(f"({shown})"):
                return next(d for d, c in back.items() if c == canon)
        return canon


def hash_text(s: str) -> int:
    h = 0
    for ch in s[:4000]:
        h = (h * 131 + ord(ch)) % 1_000_000_007
    return h


class MockLogprob:
    """logprob 감사용 가짜 분포: 첫 보기에 확률이 몰리고 나머지는 꼬리."""
    model = "mock"

    def logprobs(self, messages, seed=0, top=20):
        rng = random.Random(f"{seed}|{len(messages[-1]['content'])}")
        n = messages[-1]["content"].count(" / ") + 1
        ws = [0.85] + [rng.random() * 0.15 / max(1, n - 1) for _ in range(n - 1)]
        start = 0 if "0=" in messages[-1]["content"] else 1
        return [(str(start + i), math.log(max(w, 1e-9))) for i, w in enumerate(ws)]
