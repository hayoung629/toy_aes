"""공용 도구: 데이터 읽기, 평가, QWK 임계값 보정."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import TRAITS, qwk, score, score_subsets, table  # noqa: E402


def load(split, data=ROOT / "data"):
    return pd.read_json(Path(data) / f"{split}.jsonl", lines=True)


def raters(df, t):
    return np.array(df[t + "_raters"].tolist(), float)


def qwk_cut(pred, r, cuts):
    """연속 예측을 임계값 cuts(4개)로 1–5 정수로 바꾼 뒤 각 채점자와의 QWK 평균."""
    c = 1 + np.searchsorted(np.sort(cuts), pred, side="right")
    return np.mean([qwk(c, r[:, i]) for i in range(r.shape[1])])


def apply_cuts(pred, cuts):
    """임계값으로 정수 점수를 만든다. evaluate.py는 반올림하므로 정수(=x.0)로 넘긴다."""
    return (1 + np.searchsorted(np.sort(cuts), pred, side="right")).astype(float)


def fit_cuts(pred, r, n_iter=3):
    """좌표 하강으로 QWK가 최대가 되는 임계값 4개를 찾는다 (val에서만 사용)."""
    cuts = np.array([1.5, 2.5, 3.5, 4.5])
    grid = np.linspace(1.0, 5.0, 161)
    best = qwk_cut(pred, r, cuts)
    for _ in range(n_iter):
        for k in range(4):
            lo = cuts[k - 1] if k else 0.5
            hi = cuts[k + 1] if k < 3 else 5.5
            for g in grid[(grid > lo) & (grid < hi)]:
                c2 = cuts.copy(); c2[k] = g
                s = qwk_cut(pred, r, c2)
                if s > best:
                    best, cuts = s, c2
    return cuts, best
