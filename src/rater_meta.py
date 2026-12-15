"""분석 전용: 원본 라벨 JSON에서 채점자 id·답안 출처를 읽어 data/meta.csv로 저장한다.
모델 입력으로는 쓰지 않는다 (채점 과정의 메타데이터이므로). 라벨 노이즈 분석(질문 3, 6)에만 쓴다.

    python src/rater_meta.py --data <71818 폴더>
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prepare import iter_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    a = ap.parse_args()
    rows = []
    for split, name, lab in iter_labels(a.data):
        v = lab.get("expert", {}).get("score", {})
        ans = lab["essay_answer"]
        rows.append({"id": Path(name).stem, "rater1": v.get("votes_1", {}).get("id"), "rater2": v.get("votes_2", {}).get("id"),
                     "reference": ans.get("reference"), "region": ans.get("region")})
    out = Path(__file__).resolve().parent.parent / "data" / "meta.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows):,} -> {out}")


if __name__ == "__main__":
    main()
