"""1단계. 논문 uuid 목록 검증과 하위 표본 추출.

- 논문 README의 SHA-256과 대조해 파일이 바뀌지 않았는지 확인한다.
- 1k 목록에서 seed 고정으로 n명을 뽑는다 (정렬된 목록 → random.Random(seed).sample).
"""
from __future__ import annotations
import hashlib
import random
from pathlib import Path

from . import DATA

EXPECTED_SHA256 = {
    "npk_sample_10k.uuids.txt": "9463e5198c8cdbbe2828492af3decb43ea66d79bddb1ecae0369044f93477b96",
    "npk_sample_1k.uuids.txt": "8340706122d1cd8b6727146d9a944778f6268c4615f712f6e077137a7bb80995",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data_dir: Path = DATA) -> dict[str, str]:
    """두 uuid 파일의 해시를 확인하고 1k ⊂ 10k 관계를 점검."""
    for name, want in EXPECTED_SHA256.items():
        got = sha256(data_dir / name)
        if got != want:
            raise ValueError(f"SHA-256 불일치: {name} {got} != {want}")
    k10 = read_uuids(data_dir / "npk_sample_10k.uuids.txt")
    k1 = read_uuids(data_dir / "npk_sample_1k.uuids.txt")
    assert len(k10) == 10_000 and len(k1) == 1_000 and set(k1) <= set(k10)
    return EXPECTED_SHA256


def read_uuids(path: Path) -> list[str]:
    return [u for u in path.read_text().split("\n") if u]


def draw(n: int, seed: int = 20261019, frame: str = "1k", data_dir: Path = DATA) -> list[str]:
    """frame(1k|10k)에서 n명 비복원 추출. n이 frame 크기 이상이면 전체를 그대로 돌려준다."""
    src = read_uuids(data_dir / f"npk_sample_{frame}.uuids.txt")
    src = sorted(src)
    if n >= len(src):
        return src
    return sorted(random.Random(seed).sample(src, n))


def write_uuids(uuids: list[str], path: Path) -> str:
    """논문과 같은 형식(LF, 끝 줄바꿈 없음)으로 저장하고 SHA-256을 돌려준다."""
    body = "\n".join(uuids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, newline="\n")
    return hashlib.sha256(body.encode()).hexdigest()
