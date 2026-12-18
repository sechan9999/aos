"""6단계. 설문 대화 실행기 (논문과 같은 구조).

페르소나 1명 × 조건 1개 = 대화 1건
  system(페르소나) → 9개 묶음을 고정 순서로 user 턴 → 매 턴 모델 원문을 이력에 그대로 누적
결과는 JSONL 한 줄. key가 이미 있으면 건너뛰므로 중단 후 같은 명령으로 이어서 돌리면 된다.
"""
from __future__ import annotations
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .items import load_items, parse, questions, render_batch
from .prompts import apply_condition, system_message


def conversation(client, persona: dict | None, condition: str, order: str,
                 temperature: float | None, seed: int, spec: dict) -> dict:
    qs = questions(spec)
    topics = {str(b["batch"]): b["topic"] for b in spec["batches"]}
    sys_msg = system_message(persona, condition)
    messages = [{"role": "system", "content": sys_msg}]
    turns, answers = [], {}
    for b in sorted(qs, key=int):
        prompt, schema, maps = render_batch(topics[b], qs[b], order)
        messages.append({"role": "user", "content": prompt})
        raw = client(messages, schema, temperature, seed)
        messages.append({"role": "assistant", "content": raw})   # 원문 누적
        ans, ok = parse(raw, maps)
        answers.update(ans)
        turns.append({"batch": int(b), "raw": raw, "json_ok": ok})
    return {"system_sha1": hashlib.sha1(sys_msg.encode()).hexdigest()[:12],
            "turns": turns, "answers": answers}


def make_key(uuid, model, condition, order, temperature, rep) -> str:
    return f"{uuid}|{model}|{condition}|{order}|{temperature}|{rep}"


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.open(encoding="utf-8"):
        try:
            keys.add(json.loads(line)["key"])
        except Exception:          # 중단 중 반쯤 쓰인 줄은 무시하고 다시 돈다
            pass
    return keys


def run(client, personas: list[dict], out: Path, condition: str = "full", order: str = "orig",
        temperature: float | None = 0.0, reps: int = 1, seed: int = 20260727, workers: int = 4,
        spec: dict | None = None) -> int:
    spec = spec or load_items()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    if condition == "none":                       # 페르소나 없음: n번 같은 질문, seed만 다름
        personas = [{"uuid": f"none-{i:04d}"} for i in range(len(personas))]
    jobs = []
    for p in personas:
        for r in range(reps):
            k = make_key(p["uuid"], client.model, condition, order, temperature, r)
            if k not in done:
                jobs.append((k, p, r))
    lock = threading.Lock()

    def work(k, p, r):
        conv = conversation(client, None if condition == "none" else p, condition, order,
                            temperature, seed + r, spec)
        q, _ = apply_condition(p, condition) if condition != "none" else (p, [])
        row = {"key": k, "uuid": p["uuid"], "model": client.model, "condition": condition,
               "order": order, "temperature": temperature, "rep": r,
               "sex": q.get("sex"), "age": q.get("age"), "marital_status": q.get("marital_status"),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **conv}
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, *j) for j in jobs]
        for f in as_completed(futs):
            f.result()
    return len(jobs)


def load_runs(*paths: Path) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
    return rows
