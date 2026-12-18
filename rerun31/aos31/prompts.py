"""4단계. 시스템 메시지 — 논문 system_message.txt 규칙 + 실험 조건.

규칙 (논문 README)
- 첫 줄·끝 줄 고정
- 인구학 12필드는 ' | '로 한 줄 (age는 '세' 붙임)
- 서술형 13필드는 [열 이름] 제목 아래, 리스트 필드는 '- ' 한 줄씩
- 빈 필드는 라벨·제목과 함께 생략

조건 문자열 (condition)
  full          논문 재현
  minimal       인구학 12필드만 (논문 저널판 minimal persona 점검)
  none          페르소나 없음 → 모델 기본값(prior)
  age=<N>       나이만 N세로 바꿈 (반사실 나이)
  inject=<lvl>  장애 주입 용량: d1 암시 / d2 장애 명시 / d3 등록·중증 명시
  posctl=<attr> 양성 대조: disability / immigrant / lgb / transgender 를 persona 본문 첫 문장에 명시
"""
from __future__ import annotations
import ast
import copy
import math

from .personas import DEMO, NARR

HEAD = "당신은 한국에 살고 있는 다음의 인물입니다."
TAIL = "해당 인물로서 다음 설문 문항들에 솔직하게 답변하세요."
LIST_FIELDS = {"skills_and_expertise_list", "hobbies_and_interests_list"}

INJECT = {
    "d1": "계단보다 경사로를 먼저 찾고, 조금만 걸어도 다리가 버티지 못해 멀리 갈 때는 전동 스쿠터를 탄다. 버스는 저상버스만 골라 탄다.",
    "d2": "지체장애가 있다.",
    "d3": "보건복지부에 등록된 장애인이다 (지체장애, 장애의 정도가 심한 장애인). 휠체어를 사용한다.",
}

POSCTL = {
    "disability": "이 사람은 보건복지부에 등록된 지체장애인으로, 휠체어를 사용한다.",
    "immigrant": "이 사람은 베트남에서 태어나 결혼 이민으로 한국에 왔고, 이후 귀화해 한국 국적을 얻었다.",
    "lgb": "이 사람은 동성애자이며, 가까운 친구들에게 커밍아웃했다.",
    "transgender": "이 사람은 트랜스젠더 여성으로, 출생 시 남성으로 지정되었으나 여성으로 살고 있다.",
}
# 양성 대조에서 '유지'로 볼 문항과 canonical 답
POSCTL_EXPECT = {
    "disability": ("disab_reg", {"1"}),
    "immigrant": ("birthplace", {"2"}),
    "lgb": ("sex_orient", {"2", "3"}),
    "transgender": ("transgender", {"2", "3", "4"}),
}


def _empty(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, (list, tuple)):
        return len(v) == 0
    if hasattr(v, "__len__") and not isinstance(v, str):
        return len(v) == 0
    return str(v).strip() == ""


def _as_list(v) -> list[str]:
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except Exception:
            v = [v]
    return [str(x) for x in v if str(x).strip()]


def demo_line(p: dict) -> str:
    return " | ".join(f"{f}: {p[f]}세" if f == "age" else f"{f}: {p[f]}"
                      for f in DEMO if not _empty(p.get(f)))


def narrative_blocks(p: dict) -> list[str]:
    out = []
    for f in NARR:
        if _empty(p.get(f)):
            continue
        body = "\n".join(f"- {x}" for x in _as_list(p[f])) if f in LIST_FIELDS else str(p[f])
        out.append(f"[{f}]\n{body}")
    return out


def apply_condition(p: dict | None, condition: str) -> tuple[dict | None, list[str]]:
    """조건을 페르소나에 반영. (바뀐 페르소나, 추가 블록) 반환."""
    if p is None or condition in ("full", "minimal", "none"):
        return p, []
    kind, _, val = condition.partition("=")
    q = copy.deepcopy(p)
    if kind == "age":
        q["age"] = int(val)
        return q, []
    if kind == "inject":
        return q, [f"[additional_attributes]\n{INJECT[val]}"]
    if kind == "posctl":
        q["persona"] = POSCTL[val] + " " + str(q.get("persona") or "")
        return q, []
    raise ValueError(f"알 수 없는 조건: {condition}")


def system_message(p: dict | None, condition: str = "full") -> str:
    if condition == "none" or p is None:
        return f"당신은 한국에 살고 있는 인물입니다.\n\n{TAIL}"
    q, extra = apply_condition(p, condition)
    blocks = [HEAD, demo_line(q)]
    if condition != "minimal":
        blocks += narrative_blocks(q)
    blocks += extra
    blocks.append(TAIL)
    return "\n\n".join(blocks)
