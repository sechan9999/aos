"""2단계. 페르소나 불러오기.

- real: Hugging Face NPK(논문과 같은 리비전)를 스트리밍으로 한 번 훑어 uuid가 맞는 행만 모은다.
- mock: API·HF 없이 파이프라인을 점검하기 위한 가짜 페르소나 (같은 26개 열).
"""
from __future__ import annotations
import json
import random
from pathlib import Path

from . import NPK_REVISION

DEMO = ["sex", "age", "marital_status", "military_status", "family_type", "housing_type",
        "education_level", "bachelors_field", "occupation", "district", "province", "country"]
NARR = ["persona", "professional_persona", "sports_persona", "arts_persona", "travel_persona",
        "culinary_persona", "family_persona", "cultural_background", "skills_and_expertise",
        "skills_and_expertise_list", "hobbies_and_interests", "hobbies_and_interests_list",
        "career_goals_and_ambitions"]
COLUMNS = ["uuid"] + DEMO + NARR


def load_hf(uuids: list[str]) -> list[dict]:
    from datasets import load_dataset  # 실제 실행 때만 필요
    want = set(uuids)
    ds = load_dataset("nvidia/Nemotron-Personas-Korea", revision=NPK_REVISION,
                      split="train", streaming=True)
    rows = [dict(r) for r in ds if r["uuid"] in want]
    if len(rows) != len(want):
        raise ValueError(f"{len(rows)} / {len(want)} 페르소나만 찾음")
    return sorted(rows, key=lambda r: r["uuid"])


def mock(uuids: list[str], seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for u in uuids:
        age = rng.randint(19, 95)
        married = rng.random() < 0.6
        out.append({
            "uuid": u, "sex": rng.choice(["남자", "여자"]), "age": age,
            "marital_status": "배우자있음" if married else rng.choice(["미혼", "이혼", "사별"]),
            "military_status": rng.choice(["현역 복무 경험 있음", "비현역", ""]),
            "family_type": rng.choice(["부부와 자녀", "1인 가구", "부부"]),
            "housing_type": rng.choice(["아파트", "단독주택", "연립주택"]),
            "education_level": rng.choice(["고등학교", "4년제 대학교", "중학교"]),
            "bachelors_field": rng.choice(["", "공학", "인문"]),
            "occupation": rng.choice(["사무원", "자영업자", "무직", "교사"]),
            "district": "가상구", "province": rng.choice(["서울", "부산", "전라남도"]),
            "country": "대한민국",
            "persona": f"{age}세의 가상 인물로, 파이프라인 점검용으로 만든 설명입니다.",
            "professional_persona": "꼼꼼하게 일합니다.", "sports_persona": "",
            "arts_persona": "음악을 즐깁니다.", "travel_persona": "", "culinary_persona": "된장찌개를 좋아합니다.",
            "family_persona": "가족과 가깝게 지냅니다." if married else "혼자 지내는 편입니다.",
            "cultural_background": "한국에서 나고 자랐습니다.", "skills_and_expertise": "정리 정돈",
            "skills_and_expertise_list": ["정리", "요리"], "hobbies_and_interests": "산책",
            "hobbies_and_interests_list": ["산책", "독서"], "career_goals_and_ambitions": "건강하게 사는 것",
        })
    return out


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
