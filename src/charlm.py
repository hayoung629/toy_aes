"""자기 지도 맞춤법 '놀람도' 특징 (NumPy 문자 언어 모델).

expression_2 >= 4인 train 글로 '앞뒤 4글자(공백 포함)를 보고 가운데 글자 맞히기'를 학습한다.
맞춤법이 틀린 글자(예: '겆은', '같데')는 모델이 낮은 확률을 준다. 글마다 놀람도 통계를 특징으로 쓴다.
spacing.py와 같은 2-fold 교차 적합으로 누수를 막는다.

    python src/charlm.py   # -> features/charlm_{train,val,test}.npy, features/charlm_names.json
"""
import json
import time
import zlib
from collections import Counter

import numpy as np

from common import ROOT, load
from nn import CharLM

C = 4
PAD, UNK, SPACE = 0, 1, 2
OUT = ROOT / "features"
NAMES = ["lm_nll_mean", "lm_nll_top5", "lm_nll_top10", "lm_cnt_p1e-3_log", "lm_rate_p1e-3",
         "lm_cnt_p1e-4_log", "lm_rate_p1e-4", "lm_unk_cnt_log"]


def build_vocab(texts, size=2000):
    cnt = Counter(c for t in texts for c in t if not c.isspace())
    return {c: i + 3 for i, (c, _) in enumerate(cnt.most_common(size))}


def encode(text, vocab):
    out, prev_space = [], False
    for c in text:
        if c.isspace():
            if out and not prev_space:
                out.append(SPACE)
            prev_space = True
        else:
            out.append(vocab.get(c, UNK)); prev_space = False
    return np.array(out, np.int32)


def make_xy(texts, vocab):
    Xs, ys, owner = [], [], []
    for k, t in enumerate(texts):
        ids = encode(t, vocab)
        pad = np.concatenate([np.full(C, PAD, np.int32), ids, np.full(C, PAD, np.int32)])
        pos = np.where(ids > SPACE)[0]            # 실제 글자(공백·UNK 제외) 위치만 맞힌다
        if not len(pos):
            continue
        ctx = np.r_[np.arange(-C, 0), np.arange(1, C + 1)]
        Xs.append(pad[pos[:, None] + C + ctx[None, :]]); ys.append(ids[pos]); owner.append(np.full(len(pos), k, np.int32))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(owner)


def essay_features(lp, owner, n, texts, vocab):
    nll = -lp
    F = np.zeros((n, len(NAMES)), np.float32)
    cnt = np.maximum(np.bincount(owner, minlength=n), 1)
    F[:, 0] = np.bincount(owner, nll, n) / cnt
    order = np.lexsort((-nll, owner)); so, sn = owner[order], nll[order]
    start = np.searchsorted(so, np.arange(n))
    for k in range(n):
        F[k, 1] = sn[start[k]:start[k] + 5].mean(); F[k, 2] = sn[start[k]:start[k] + 10].mean()
    j = 3
    for thr in (1e-3, 1e-4):
        c = np.bincount(owner, (lp < np.log(thr)).astype(float), n)
        F[:, j] = np.log1p(c); F[:, j + 1] = c / cnt; j += 2
    F[:, 7] = [np.log1p(sum(1 for ch in t if not ch.isspace() and ch not in vocab)) for t in texts]
    return F


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    tr, va, te = load("train"), load("val"), load("test")
    vocab = build_vocab(tr.text)
    V = len(vocab) + 3
    fold = np.array([zlib.crc32(i.encode()) % 2 for i in tr.id])
    clean = tr.expression_2.to_numpy() >= 4
    feats = {"train": np.zeros((len(tr), len(NAMES)), np.float32)}
    ev = {s: (d, make_xy(d.text.tolist(), vocab)) for s, d in (("val", va), ("test", te))}
    lps = {"val": [], "test": []}
    for f in (0, 1):
        sel = np.where((fold == f) & clean)[0]
        X, y, _ = make_xy(tr.text.iloc[sel].tolist(), vocab)
        log(f"fold {f}: 글자 {len(y):,}개")
        m = CharLM(V, C=C, seed=f).fit(X, y, epochs=2, log=log)
        other = np.where(fold != f)[0]
        texts = tr.text.iloc[other].tolist()
        Xo, yo, oo = make_xy(texts, vocab)
        feats["train"][other] = essay_features(m.logprob(Xo, yo), oo, len(other), texts, vocab)
        for s in lps:
            lps[s].append(m.logprob(ev[s][1][0], ev[s][1][1]))
    for s, (d, (X, y, o)) in ev.items():
        lp = np.log(np.mean(np.exp(lps[s]), 0) + 1e-12)
        feats[s] = essay_features(lp, o, len(d), d.text.tolist(), vocab)
    OUT.mkdir(exist_ok=True)
    for s, F in feats.items():
        np.save(OUT / f"charlm_{s}.npy", F)
    (OUT / "charlm_names.json").write_text(json.dumps(NAMES))
    log("done")


if __name__ == "__main__":
    main()
