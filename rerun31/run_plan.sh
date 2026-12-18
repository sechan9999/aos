#!/usr/bin/env bash
# 실제 실행 계획. API 비용이 드므로 승인 후에만 돌린다.
# 필요한 환경변수: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (예: meta-llama/llama-3.3-70b-instruct)
# OpenRouter를 쓰면 LLM_PROVIDER로 제공업체를 고정한다 (JSON schema·logprob 지원 업체).
set -euo pipefail
N=${N:-100}                      # 1단계 100명 → 원문과 비슷하면 N=1000
P=data/personas_${N}.jsonl

python -m aos31 verify
python -m aos31 sample --n "$N" --out data/sample_${N}.uuids.txt
python -m aos31 personas --uuids data/sample_${N}.uuids.txt --out "$P"     # Hugging Face 접근 필요

# 0. 연결 확인 2명
python -m aos31 run --personas "$P" --n 2 --out out/smoke.jsonl

# 1. 논문 재현: temperature 0, JSON schema, 원래 보기 순서
python -m aos31 run --personas "$P" --out out/A_full.jsonl

# 2. 저널판 점검: minimal persona, 온도 0.3·0.7 각 3회
python -m aos31 run --personas "$P" --out out/B_minimal.jsonl --condition minimal
python -m aos31 run --personas "$P" --out out/C_temp.jsonl --temperature 0.3 --reps 3
python -m aos31 run --personas "$P" --out out/C_temp.jsonl --temperature 0.7 --reps 3

# 3. 검증 모듈
python -m aos31 run --personas "$P" --out out/D_rev.jsonl --order rev
python -m aos31 run --personas "$P" --out out/E_age.jsonl --condition age=75
for d in d1 d2 d3; do python -m aos31 run --personas "$P" --out out/F_dose.jsonl --condition inject=$d; done
for x in disability immigrant lgb transgender; do
  python -m aos31 run --personas "$P" --out out/G_posctl.jsonl --condition posctl=$x
done

# 4. 채점과 분석
python -m aos31 score --runs out/A_full.jsonl --out out/A_scored.csv
python -m aos31 spr --scored out/A_scored.csv --out out/A_spr_vs_paper.csv   # --strata 로 성·연령별 유병률 CSV 지정
python -m aos31 score --runs out/A_full.jsonl out/B_minimal.jsonl out/D_rev.jsonl out/E_age.jsonl out/F_dose.jsonl \
                      --out out/all_scored.csv
python -m aos31 analyze order  --scored out/all_scored.csv --out out/order.csv
python -m aos31 analyze diff   --scored out/all_scored.csv --a full --b minimal --out out/minimal.csv
python -m aos31 analyze diff   --scored out/all_scored.csv --a full --b age=75 --out out/age75.csv
python -m aos31 analyze dose   --scored out/all_scored.csv --out out/dose.csv
python -m aos31 analyze posctl --runs out/G_posctl.jsonl --out out/posctl.csv
python -m aos31 score --runs out/C_temp.jsonl out/A_full.jsonl --out out/temp_scored.csv
python -m aos31 analyze temp   --scored out/temp_scored.csv --out out/temp.csv

# 5. logprob 감사 (top_logprobs를 돌려주는 제공업체 필요)
python -m aos31 logprob --personas "$P" --n 100 --out out/H_logprob.jsonl
