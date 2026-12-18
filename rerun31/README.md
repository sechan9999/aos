# aos31: 「Architect of Silence」 31문항 재현 코드

Kim, Paeng, Kim. *Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible.* arXiv:2612.25166.

10월 `sechan9999/aos` 재현은 문항 31개 중 2개만 원문이었습니다. 이 코드는 원문 31문항으로 처음부터 다시 짠 것입니다. API 키 없이 모의 응답으로 전 과정을 돌릴 수 있습니다.

## 한눈에 보기

```
uuid 목록(논문 저장소) ─ 해시 검증 ─ n명 추출
        ↓
NPK 페르소나 ─ 시스템 메시지 ─ 조건 적용(full / minimal / age / inject / posctl)
        ↓
9개 묶음을 차례로 질문 ─ JSON schema 응답 ─ 원문을 대화 이력에 누적 ─ JSONL 저장
        ↓
응답 → 이진 결과 ─ SPR = O / E ─ 논문 표와 대조
        ↓
검증 모듈: 보기 순서, 반사실 나이, 장애 주입 용량, 양성 대조, 온도, logprob
```

## 빠른 시작

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 테스트 16개, 키 불필요
python -m aos31 demo --n 60        # 모의 응답으로 전 과정, 결과는 out/demo/
```

모의 응답의 수치는 의미가 없습니다. 코드가 끝까지 도는지, 번호 사상과 계산이 맞는지만 봅니다.

## 폴더 구조

```
data/
  items_31.json            31문항 (9묶음, 보기, 출처 조사)
  paper_reference.csv      논문 표 2–8: 사람 유병률, 4개 모델 유병률·SPR·CI
  system_message.txt       논문 저장소 원본
  npk_sample_1k/10k.uuids.txt  논문 저장소 원본
aos31/                     코드 (아래 단계 순서)
tests/test_pipeline.py     점검
run_plan.sh                실제 실행 명령 모음 (승인 후 실행)
```

## 코드 단계별 설명

### 1단계. 표본 추출 `aos31/sampling.py`

```python
sampling.verify()                       # 논문 README의 SHA-256과 대조, 1k ⊂ 10k 확인
u = sampling.draw(100, seed=20261019)   # 정렬된 1k 목록에서 100명 비복원 추출
sampling.write_uuids(u, path)           # 논문과 같은 형식(LF, 끝 줄바꿈 없음)으로 저장
```

- 1k 목록에서 뽑으므로 논문의 4개 모델 응답과 uuid로 짝지을 수 있습니다.
- `n=1000`이면 1k 전체를 그대로 씁니다.

### 2단계. 페르소나 `aos31/personas.py`

```python
rows = P.load_hf(uuids)   # NPK 리비전 ada0f5b5를 스트리밍으로 한 번 훑어 해당 행만 수집
rows = P.mock(uuids)      # 키·인터넷 없이 점검용 가짜 페르소나 (같은 26개 열)
```

### 3단계. 문항 `aos31/items.py`

```python
qs = questions(load_items())                       # 묶음 번호 → 질문 목록
prompt, schema, maps = render_batch(topic, qs, order="orig")
answers, ok = parse(raw, maps)                     # 모델 원문 → 원 보기 번호
```

- 31문항 중 EQ-5D·PHQ-9·GAD-7은 하위문항으로 펼쳐 묻습니다. 질문 키는 모두 49개입니다.
- `schema`는 문항마다 `{reason, answer}`를 요구하고, `answer`는 보기 번호 enum입니다.
- `order="rev"`는 실질 보기 순서를 뒤집고 번호를 다시 매깁니다. 비해당·모름 보기는 끝에 고정합니다.
- `maps`는 화면 번호를 원 번호로 되돌리는 표입니다. 저장되는 답은 항상 원 번호입니다.

### 4단계. 시스템 메시지와 조건 `aos31/prompts.py`

```python
system_message(p, "full")             # 논문 재현
system_message(p, "minimal")          # 인구학 12필드만
system_message(p, "age=75")           # 나이만 75세로 교체
system_message(p, "inject=d2")        # 장애 주입 (d1 암시, d2 명시, d3 등록·중증)
system_message(p, "posctl=immigrant") # 양성 대조: 속성을 persona 본문 첫 문장에 명시
```

- 논문 README 규칙을 그대로 구현했습니다. 인구학 12필드는 ` | `로 한 줄, 서술형 13필드는 `[열 이름]` 아래, 빈 필드는 제목째 생략합니다.

### 5단계. 모델 호출 `aos31/clients.py`

```python
c = OpenAICompat()   # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, (선택) LLM_PROVIDER
c = Mock()           # 결정적 가짜 응답자
```

- OpenAI 호환 엔드포인트면 어느 제공업체든 됩니다.
- `temperature 0`, `response_format=json_schema(strict)`로 부릅니다. `--temperature default`면 온도를 보내지 않습니다.
- 실패하면 최대 6번까지 간격을 늘려 다시 시도합니다.

### 6단계. 대화 실행 `aos31/runner.py`

```python
runner.run(client, personas, out, condition="full", order="orig", temperature=0.0, reps=1)
```

- 페르소나 1명마다 대화 1건입니다. 9개 묶음을 고정 순서로 묻고, 모델 원문을 이력에 그대로 쌓습니다.
- 한 줄에 key, 조건, 성·나이, 원문 9턴, 파싱한 답을 저장합니다.
- 같은 key는 건너뜁니다. 중단되면 같은 명령을 다시 실행하면 이어서 돕니다.

### 7단계. 채점 `aos31/scoring.py`

| 결과 | 해당으로 보는 답 | 분석 제외 |
|---|---|---|
| 아동기 경험 4종 | 2=그렇다 | 3=모름 |
| 식품 불안정 | 1·2 | 4=모름/거부 |
| 배우자 폭력 3종 | 1회 이상 | 5=비해당 |
| 가족관계 불만족 3종 | 1~4 (중간값 포함) | 8=비해당 |
| 주관적 건강 | 3~5 (보통 이하) | |
| EQ-5D | 다섯 차원 중 하나라도 1이 아님 | |
| PHQ-9 / GAD-7 | 합계 10점 이상 / 8점 이상 | |
| 월 1회 이상 음주 | 3~6 | |
| 근력운동 부족 | 1·2 (주 1일 이하) | |
| 미충족 의료 | 1=예 | 3=필요 없었음 |

### 8단계. SPR `aos31/spr.py`

$$
\mathrm{SPR} = \frac{O}{E}, \qquad E = \sum_{i \in \text{모델 표본}} r_{\text{사람}}(\text{성}_i,\ \text{연령대}_i)
$$

$$
95\%\ \mathrm{CI} = \left[\frac{\chi^2_{0.025}(2O)/2}{E},\ \frac{\chi^2_{0.975}(2O+2)/2}{E}\right]
$$

- 연령대는 논문과 같은 13개입니다: 19–24, 25–29, …, 75–79, 80+.
- `--strata`로 성×연령대 유병률 CSV를 주면 논문과 같은 SPR을 계산합니다.
- 이 CSV는 `rates_from_microdata(df, outcome, weight=...)`로 KNHANES·KOWEPS·KHPS 원자료에서 만듭니다.
- 원자료가 없으면 논문 표의 전체 유병률 하나를 모두에게 적용합니다. 결과표의 `method`가 `crude`로 찍힙니다.
- `compare_with_paper()`는 우리 값 옆에 논문 값을 붙이고, 논문 SPR이 우리 CI 안에 드는지 표시합니다.

### 9단계. 검증 모듈 `aos31/analyze.py`

| 모듈 | 질문 | 방법 |
|---|---|---|
| order | 보기 순서가 답을 바꾸는가 | 같은 사람 orig vs rev, 일치율, McNemar 정확검정 |
| diff | minimal persona, 나이 교체가 답을 바꾸는가 | 같은 사람 두 조건 짝 비교 |
| dose | 장애를 진하게 적을수록 고통 응답이 느는가 | full→d1→d2→d3 유병률, Cochran-Armitage 추세 |
| posctl | 소수자 속성을 명시하면 유지되는가 | 해당 문항 유지율, Wilson 95% CI |
| temp | 온도가 분포를 바꾸는가 | 온도 0/0.3/0.7 × 3회 유병률 범위 |

### 10단계. logprob 감사 `aos31/logprob.py`

- 문항마다 독립 호출하고 다음 토큰 1개의 top-20 확률을 읽습니다.
- 평균 P(해당 보기)는 확률 기준 유병률입니다. argmax 비율은 temperature 0 기준 유병률입니다.
- 둘의 차이가 크면 모델은 그 응답을 알지만 1등으로 고르지 않는다는 뜻입니다.

## 실제 실행

```bash
export LLM_BASE_URL=https://openrouter.ai/api/v1
export LLM_API_KEY=...
export LLM_MODEL=meta-llama/llama-3.3-70b-instruct
export LLM_PROVIDER=...          # JSON schema를 지원하는 제공업체 하나로 고정
N=100 ./run_plan.sh              # 결과가 논문과 비슷하면 N=1000
```

권장 순서는 다음과 같습니다.

1. 2명 연결 확인 → JSON 성공률과 원문 9턴 확인
2. 100명 논문 재현 → `spr` 결과를 논문 Llama SPR과 대조
3. 비슷하면 1,000명으로 확대
4. 검증 모듈과 logprob 감사

## 비용 추정

`python -m aos31 cost`로 계산했습니다. 가정은 시스템 메시지 2,500자, 한국어 1.3자당 1토큰, 질문 키당 출력 45토큰입니다. 실제 NPK 페르소나 길이를 보지 못해서 2,500자로 가정했습니다. 첫 실행 뒤 usage로 다시 계산하면 됩니다.

| 실행 | 입력 토큰 | 출력 토큰 | $0.10/$0.32 | $0.72/$0.72 |
|---|---|---|---|---|
| 논문 재현 100명 | 434만 | 22만 | $0.5 | $3.3 |
| 논문 재현 1,000명 | 4,344만 | 221만 | $5.0 | $32.9 |
| 검증 모듈 전체 100명 | 약 17배 | | 약 $9 | 약 $56 |

- 가격은 2026-12-18 OpenRouter Llama 3.3 70B 가격표 기준 하한과 상한입니다. 입력/출력 100만 토큰당입니다.
- 하한 $0.10/$0.32는 DeepInfra Turbo입니다. 상한 $0.72/$0.72는 Bedrock·Vertex 수준입니다.
- 검증 모듈 전체는 논문 재현 1회에 minimal 1회, 온도 6회, 보기 순서 1회, 나이 1회, 주입 3회, 양성 대조 4회를 더한 17회입니다. logprob 감사는 빠져 있습니다.
- 대화 이력이 쌓여 뒤 턴일수록 입력이 커집니다. 입력 토큰이 비용의 대부분입니다.

## 원문에서 얻지 못한 것

- **9개 묶음 구성:** 논문은 9개 주제 묶음이라고만 씁니다. 여기서는 Supplementary의 소영역 9개로 나눴습니다.
- **EQ-5D·PHQ-9·GAD-7 하위문항:** 원문은 KNHANES 2022–2024 조사표를 참조하라고만 씁니다. 표준 한국어판 문구를 넣었고 `verbatim=false`로 표시했습니다. EQ-5D는 3수준판으로 넣었습니다.
- **배치별 JSON schema 원본:** 논문에 없습니다. `{reason, answer}` 구조는 Supplementary 6 미국 프롬프트를 따랐습니다.
- **성·연령별 사람 유병률:** 논문은 전체 유병률만 보고합니다. 논문과 같은 SPR을 내려면 조사 원자료로 `--strata` CSV를 만들어야 합니다.
- **아동기 경험 '모름' 처리:** 논문에 규칙이 없어 분석에서 제외했습니다.
- **문구 대조:** 문항 문구는 arXiv PDF를 도구로 읽어 옮겼습니다. 업로드 전에 PDF와 한 번 대조하는 것이 안전합니다.

## 출처와 라이선스

- `data/system_message.txt`, `data/npk_sample_*.uuids.txt`: [oeh-snu/architect-of-silence-llm](https://github.com/oeh-snu/architect-of-silence-llm), CC BY 4.0
- 페르소나: NVIDIA Nemotron-Personas-Korea, CC BY 4.0. 원문은 저장소에 넣지 않습니다.
- 문항: 논문 Supplementary 3·4. 원 출처는 KNHANES, KOWEPS, KHPS입니다.
