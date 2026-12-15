"""자기 지도 띄어쓰기 검사기 (NumPy MLP).

채점 점수가 만점인(기본 expression_2 = 5, --min_score) train 글의 띄어쓰기를 '정답'으로 삼아
'이 글자 뒤에 띄어쓰기가 오는가'를 예측하는 문자 창 MLP를 학습한다.
그 뒤 글마다 모델과 학생의 띄어쓰기가 어긋난 곳을 세어 특징으로 쓴다.

누수 방지(교차 적합): train을 id 기준 2-fold로 나눠 fold A 모델로 fold B의 특징을,
fold B 모델로 fold A의 특징을 만든다. val/test 특징은 두 모델 확률의 평균으로 만든다.

    python src/spacing.py [--min_score 5] [--tag spacing]  # -> features/spacing_{train,val,test}.npy, features/spacing_names.json
"""
import json
import time
import zlib
from collections import Counter

import numpy as np

from common import ROOT, load
from nn import SpacingMLP

L, R = 6, 6          # 창: 글자 i-5..i (왼쪽 6) + i+1..i+6 (오른쪽 6)
NB = 4               # 이웃 간격 i-4..i-1, i+1..i+4의 실제 띄어쓰기(0/1)도 입력으로 준다
PAD, UNK = 0, 1
OUT = ROOT / "features"


def build_vocab(texts, size=2500):
    cnt = Counter(c for t in texts for c in t if not c.isspace())
    return {c: i + 2 for i, (c, _) in enumerate(cnt.most_common(size))}


def essay_gaps(text, vocab):
    """공백을 뺀 글자 id 배열과 각 글자 뒤 띄어쓰기 여부. 마지막 글자 뒤 간격은 뺀다."""
    ids, y = [], []
    for c in text:
        if c.isspace():
            if y:
                y[-1] = 1
        else:
            ids.append(vocab.get(c, UNK)); y.append(0)
    return np.array(ids, np.int32), np.array(y[:-1], np.float32)


def windows(ids, y):
    n = len(ids)
    pad = np.concatenate([np.full(L - 1, PAD, np.int32), ids, np.full(R, PAD, np.int32)])
    # 간격 i(글자 i와 i+1 사이)에 대한 창: pad[i .. i+L+R-1]
    idx = np.arange(n - 1)[:, None] + np.arange(L + R)[None, :]
    # 이웃 간격의 띄어쓰기 (글 밖은 1 = 경계로 취급)
    yp = np.concatenate([np.ones(NB, np.int32), y.astype(np.int32), np.ones(NB, np.int32)])
    off = np.r_[np.arange(-NB, 0), np.arange(1, NB + 1)]
    nb = yp[np.arange(n - 1)[:, None] + NB + off[None, :]]
    return np.hstack([pad[idx], nb]).astype(np.int32)


def make_xy(texts, vocab):
    Xs, ys, owner = [], [], []
    for k, t in enumerate(texts):
        ids, y = essay_gaps(t, vocab)
        if len(ids) < 2:
            continue
        Xs.append(windows(ids, y)); ys.append(y); owner.append(np.full(len(y), k, np.int32))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(owner)


THR = (0.8, 0.95, 0.99)
NAMES = (["sp_n_gaps_log", "sp_nll_mean", "sp_nll_top5", "sp_nll_sum_log"]
         + [f"sp_{kind}_{w}_{t}" for t in THR for kind in ("miss", "extra") for w in ("cnt_log", "rate")])


def essay_features(p, y, owner, n):
    """간격별 확률 p와 실제 y -> 글 n편의 특징 행렬."""
    nll = -(y * np.log(p + 1e-6) + (1 - y) * np.log(1 - p + 1e-6))
    F = np.zeros((n, len(NAMES)), np.float32)
    gaps = np.bincount(owner, minlength=n).astype(float)
    g = np.maximum(gaps, 1)
    F[:, 0] = np.log1p(gaps)
    F[:, 1] = np.bincount(owner, nll, n) / g
    order = np.lexsort((-nll, owner))
    top = np.zeros(n)
    so, sn = owner[order], nll[order]
    start = np.searchsorted(so, np.arange(n))
    for k in range(n):
        top[k] = sn[start[k]:start[k] + 5].mean() if gaps[k] else 0
    F[:, 2] = top
    F[:, 3] = np.log1p(np.bincount(owner, nll, n))
    j = 4
    for t in THR:
        miss = np.bincount(owner, ((y == 0) & (p > t)).astype(float), n)   # 띄어야 할 곳을 붙임
        extra = np.bincount(owner, ((y == 1) & (p < 1 - t)).astype(float), n)  # 붙여야 할 곳을 띄움
        for c in (miss, extra):
            F[:, j] = np.log1p(c); F[:, j + 1] = c / g; j += 2
    return F


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_score", type=float, default=5.0, help="학습에 쓸 '깨끗한' 글의 expression_2 하한")
    ap.add_argument("--tag", default="spacing", help="출력 파일 접두어")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    tr, va, te = load("train"), load("val"), load("test")
    vocab = build_vocab(tr.text)
    fold = np.array([zlib.crc32(i.encode()) % 2 for i in tr.id])
    clean = tr.expression_2.to_numpy() >= args.min_score

    feats = {"train": np.zeros((len(tr), len(NAMES)), np.float32)}
    probs_eval = {"val": [], "test": []}
    Xe = {s: make_xy(d.text.tolist(), vocab) for s, d in (("val", va), ("test", te))}
    for f in (0, 1):
        sel = np.where((fold == f) & clean)[0]
        X, y, _ = make_xy(tr.text.iloc[sel].tolist(), vocab)
        log(f"fold {f}: {len(sel):,}편, 간격 {len(y):,}개, 띄어쓰기 비율 {y.mean():.3f}")
        m = SpacingMLP(len(vocab) + 2, W=L + R, n_extra=2 * NB, seed=f).fit(X, y, epochs=4, log=log)
        other = np.where(fold != f)[0]
        Xo, yo, oo = make_xy(tr.text.iloc[other].tolist(), vocab)
        po = m.predict(Xo)
        log(f"  held-out fold 간격 정확도 {np.mean((po > 0.5) == yo):.4f}")
        sub = essay_features(po, yo, oo, len(other))
        feats["train"][other] = sub
        for s in probs_eval:
            probs_eval[s].append(m.predict(Xe[s][0]))
    for s, d in (("val", va), ("test", te)):
        p = np.mean(probs_eval[s], 0)
        X, y, o = Xe[s]
        log(f"{s} 간격 정확도 {np.mean((p > 0.5) == y):.4f}")
        feats[s] = essay_features(p, y, o, len(d))
    OUT.mkdir(exist_ok=True)
    for s, F in feats.items():
        np.save(OUT / f"{args.tag}_{s}.npy", F)
    prefix = "sp_" if args.tag == "spacing" else args.tag + "_"
    (OUT / f"{args.tag}_names.json").write_text(json.dumps([prefix + x[3:] for x in NAMES]))
    log("done")


if __name__ == "__main__":
    main()
