#!/bin/bash
# 전체 실험 재현 (python prepare.py --data <AI Hub 폴더> 실행 뒤). CPU 2코어 기준 약 2–3시간.
set -e
python baseline.py
python src/spacing.py --min_score 4 --tag spacing     # 자기 지도 띄어쓰기 검사기 (점수 4 이상 글로 학습)
python src/spacing.py --min_score 5 --tag spacing5    # 같은 검사기, 만점 글로만 학습
python src/charlm.py                                  # 자기 지도 문자 언어 모델 (맞춤법 놀람도)
python src/rules.py                                   # 규칙 기반 맞춤법 검사기
python src/features.py                                # 길이·반복·구체성·핵심어·지시문 특징
# 주 모델: 두 특성 멀티태스크, 모든 입력, seed 3개
python src/train.py --name full --seeds 3 --epochs 10
# 질문 5: 특성별 단일 모델
python src/train.py --name single_exp --traits expression_2 --seeds 3 --epochs 10
python src/train.py --name single_con --traits content_2 --seeds 3 --epochs 10
# 질문 1·2: 입력 묶음 제거
python src/train.py --name ngram_only --groups ngram --seeds 2 --epochs 8
python src/train.py --name no_checkers --groups ngram,hand,rel --seeds 2 --epochs 8
python src/train.py --name dense_only --groups spacing,spacing5,charlm,rules,hand,rel --seeds 2 --epochs 8
# 질문 4: 지시문 정보
python src/train.py --name no_prompt_info --groups ngram,spacing,spacing5,charlm,rules,hand --seeds 2 --epochs 8
python src/train.py --name plus_prompt --groups ngram,spacing,spacing5,charlm,rules,hand,rel,prompt --seeds 2 --epochs 8
python src/rater_meta.py --data "$1"                  # 분석 전용 채점자 메타데이터 (인자: AI Hub 폴더)
python src/spacing_demo.py
python src/analyze.py
