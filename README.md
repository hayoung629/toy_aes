# Toy AES: 자기 지도 '맞춤법 검사기' + NumPy 멀티태스크 MLP

딥러닝 기말 프로젝트. 과제 설명은 [`ASSIGNMENT.md`](ASSIGNMENT.md) (원 저장소: https://github.com/ssuai/toy_aes).
**신경망은 모두 NumPy로 직접 구현했습니다** (`src/nn.py`: 순전파·역전파·Adam, 수치 미분으로 기울기 확인).
scikit-learn은 n-gram 사전(CountVectorizer)과 표준화에만, scipy.sparse는 희소 행렬 곱에만 씁니다.

## 아이디어

1. **자기 지도 띄어쓰기 검사기** (`src/spacing.py`): 채점자가 어법 만점(또는 4점 이상)을 준 글의 띄어쓰기를
   '정답'으로 삼아, "이 글자 뒤에 띄어쓰기가 오는가"를 맞히는 문자 창 MLP를 학습합니다. 다른 글에서 모델이
   확신하는데 학생이 다르게 쓴 곳을 세면 외부 맞춤법 검사기 없이 띄어쓰기 오류 수를 추정할 수 있습니다.
2. **자기 지도 문자 언어 모델** (`src/charlm.py`): 앞뒤 네 글자로 가운데 글자를 맞히는 MLP. 철자가 틀린 글자는
   확률이 낮게 나오므로 '놀람도'가 맞춤법 오류 신호가 됩니다.
3. **규칙 기반 검사기** (`src/rules.py`): 보조 용언(`-어야 한다`), 의존 명사(`할 수`, `할 때`), 단위 명사(`첫 번째`) 등 자주 틀리는 규칙.
4. **구체성 특징** (`src/features.py`): 길이, 반복(zlib 압축률, 문장 간 유사도), 예시·수치·열거 표지, 핵심어 사용, 지시문 유사도, 지시문 상대 z-점수.
5. **멀티태스크 MLP** (`src/train.py`): 문자 2–4-gram(희소 10만) + 위 밀집 특징 → 은닉층 256 → 64 → 두 특성 점수.
   lazy Adam, dropout, val QWK 기준 조기 종료, seed 3개 앙상블, val에서 고른 QWK 임계값으로 정수화.

자기 지도 모델 특징은 2-fold 교차 적합으로 만듭니다 (fold A로 학습한 검사기가 fold B 글의 특징을 냄). val/test는 두 검사기의 평균.

## 재현

```bash
pip install -r requirements.txt
python prepare.py --data <AI Hub 71818 데이터 폴더>      # Training/, Validation/ 이 있는 폴더
bash run_all.sh <AI Hub 71818 데이터 폴더>               # 특징 생성, 모든 모델 학습, 분석, 그림 (CPU 2코어 약 2–3시간)
python evaluate.py --pred runs/full/full_test.csv --gold data/test.jsonl --ci 1000
```

`run_all.sh`의 단계를 하나씩 실행해도 됩니다. 결과: `runs/<모델>/<모델>_{val,test}.csv` (evaluate.py 형식),
`runs/analysis/` (점수표, 짝지은 부트스트랩, 그림). macOS에서 데이터 폴더 이름에 한글이 있어 경로를 못 찾으면
ASCII 이름의 심볼릭 링크를 만들어 `--data`에 주세요.

## 파일

| 파일 | 내용 |
|---|---|
| `src/nn.py` | NumPy 신경망: Adam(희소 lazy 갱신), `SpacingMLP`, `CharLM`, `ScorerMLP` |
| `src/spacing.py`, `src/charlm.py`, `src/rules.py`, `src/features.py` | 특징 생성 |
| `src/train.py` | 채점 모델 학습·예측 (입력 묶음, 단일/멀티태스크 선택) |
| `src/analyze.py`, `src/spacing_demo.py`, `src/rater_meta.py` | 평가·분석·그림 (채점자 id는 분석에만 쓰고 모델 입력에는 쓰지 않음) |
| `prepare.py`, `evaluate.py`, `baseline.py` | 과제 제공 코드 (수정 없음) |

## 결과 (test, `evaluate.py --ci 1000`)

| 모델 | expression_2 QWK (all / seen / unseen) | content_2 QWK (all / seen / unseen) |
|---|---|---|
| tfidf (기준선) | 0.481 / 0.504 / 0.288 | 0.254 / 0.273 / 0.061 |
| **full (제안)** | **0.697** [0.678, 0.716] / 0.716 / 0.534 | **0.437** [0.416, 0.460] / 0.456 / 0.237 |
| 채점자 간 (human) | 0.945 / 0.949 / 0.915 | 0.575 / 0.577 / 0.550 |

`results/`에 최종 예측(`full_test.csv`: 임계값 보정한 정수, `full_test_raw.csv`: 연속값), 점수표, 그림을 넣어 두었습니다.

## 생성형 AI 사용

코드 작성과 실험 진행에 생성형 AI(Anthropic Claude)의 도움을 받았습니다. 실험 설계와 결과 해석은 본인이 검토했습니다.
