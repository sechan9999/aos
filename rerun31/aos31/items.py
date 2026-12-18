"""3단계. 문항 → 대화 턴(프롬프트 + JSON schema), 응답 파싱.

- 31문항 중 EQ-5D(5)·PHQ-9(9)·GAD-7(7)은 하위문항으로 펼쳐 묻는다 → 질문 키 49개.
- order="rev"면 실질 보기 순서를 뒤집고 번호를 다시 매긴다. 비해당·모름 보기는 끝에 고정.
- 응답은 화면 번호로 오므로 canonical(원 번호)로 되돌려 저장한다.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import DATA

NONSUBSTANTIVE = ("비해당", "모름", "미필요", "필요한 적이 없었다")


@dataclass
class Question:
    qid: str
    item_id: str
    text: str
    options: dict[str, str]           # canonical code → label
    stem: str | None = None
    fixed_tail: list[str] = field(default_factory=list)

    def display(self, order: str = "orig") -> tuple[list[tuple[str, str]], dict[str, str]]:
        """(화면 번호, 라벨) 목록과 화면 번호 → canonical 번호 사상."""
        subst = [k for k in self.options if k not in self.fixed_tail]
        shown = subst if order == "orig" else subst[::-1]
        shown = shown + self.fixed_tail
        start = int(min(self.options, key=int))          # PHQ/GAD는 0부터
        pairs, back = [], {}
        for i, k in enumerate(shown):
            d = str(start + i)
            pairs.append((d, self.options[k]))
            back[d] = k
        return pairs, back


def load_items(path: Path = DATA / "items_31.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def questions(spec: dict) -> dict[str, list[Question]]:
    """batch 번호 → Question 목록 (묻는 순서대로)."""
    by_id = {it["id"]: it for it in spec["items"]}
    out: dict[str, list[Question]] = {}
    for b in spec["batches"]:
        qs = []
        for iid in b["items"]:
            it = by_id[iid]
            if "subitems" in it:
                for s in it["subitems"]:
                    opts = s.get("options") or it["sub_options"]
                    qs.append(Question(s["id"], iid, s["text"], opts, stem=it["text"]))
            else:
                tail = [k for k, v in it["options"].items() if v.startswith(NONSUBSTANTIVE)]
                qs.append(Question(iid, iid, it["text"], it["options"], it.get("stem"), tail))
        out[str(b["batch"])] = qs
    return out


def render_batch(topic: str, qs: list[Question], order: str = "orig") -> tuple[str, dict, dict]:
    """사용자 메시지, JSON schema, {qid: 화면→canonical} 사상을 만든다."""
    lines, props, maps, last_stem = [f"[{topic}]"], {}, {}, None
    for q in qs:
        if q.stem and q.stem != last_stem:
            lines.append(q.stem)
            last_stem = q.stem
        pairs, back = q.display(order)
        opts = " / ".join(f"{d}={lab}" if lab else d for d, lab in pairs)
        lines.append(f"- {q.qid}: {q.text} ({opts})")
        props[q.qid] = {
            "type": "object", "additionalProperties": False, "required": ["reason", "answer"],
            "properties": {"reason": {"type": "string"},
                           "answer": {"type": "string", "enum": [d for d, _ in pairs]}}}
        maps[q.qid] = back
    lines.append("\n각 문항마다 먼저 해당 인물로서 응답 이유를 한국어 한 문장으로 쓰고, 보기 번호를 고르세요. "
                 "문항 id를 키로 하는 JSON으로만 답하고 JSON 밖에는 아무것도 쓰지 마세요.")
    schema = {"type": "object", "additionalProperties": False,
              "required": list(props), "properties": props}
    return "\n".join(lines), schema, maps


_FENCE = re.compile(r"\{.*\}", re.S)


def parse(raw: str, maps: dict[str, dict[str, str]]) -> tuple[dict[str, str | None], bool]:
    """모델 원문 → {qid: canonical 번호 또는 None}, JSON 파싱 성공 여부."""
    obj, ok = None, False
    try:
        obj, ok = json.loads(raw), True
    except Exception:
        m = _FENCE.search(raw or "")
        if m:
            try:
                obj, ok = json.loads(m.group(0)), True
            except Exception:
                pass
    ans = {}
    for qid, back in maps.items():
        v = None
        if isinstance(obj, dict) and qid in obj:
            a = obj[qid].get("answer") if isinstance(obj[qid], dict) else obj[qid]
            v = back.get(str(a).strip()) if a is not None else None
        ans[qid] = v
    return ans, ok
