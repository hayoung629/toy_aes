"""NumPy 멀티태스크 MLP 채점기 학습·예측.

    python src/train.py --name full                       # 기본: 두 특성 함께, 모든 특징, seed 3개 앙상블
    python src/train.py --name exp_only --traits expression_2
    python src/train.py --name no_spacing --groups ngram,charlm,hand,rel

입력 묶음(--groups):
    ngram    문자 2–4-gram 이진 특징 (희소, train에서 df 상위 N개)
    spacing  자기 지도 띄어쓰기 검사기 특징, expression_2 >= 4 글로 학습 (src/spacing.py --min_score 4)
    spacing5 같은 검사기, 만점(expression_2 = 5) 글로만 학습 (src/spacing.py --min_score 5 --tag spacing5)
    rules    규칙 기반 맞춤법·띄어쓰기 검사기 (src/rules.py)
    charlm   자기 지도 문자 언어 모델 놀람도 특징 (src/charlm.py)
    hand     길이·반복·구체성·핵심어·지시문 유사도·학년/과목 (src/features.py)
    rel      지시문 상대 특징 (같은 지시문 글들 대비 z-점수, 정답 미사용)
    prompt   지시문 본문+핵심어의 문자 n-gram을 글 n-gram과 '교차'한 특징 (글에 나온 지시문 n-gram만 켬)

출력: runs/<name>/ 에 val/test 연속 예측(raw), val로 고른 QWK 임계값, evaluate.py용 CSV.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

from common import ROOT, TRAITS, apply_cuts, fit_cuts, load, qwk_cut, raters
from nn import ScorerMLP

FEAT = ROOT / "features"
HAND_REL = "rel_"


def dense_block(groups, split):
    cols, names = [], []
    for g in ("spacing", "spacing5", "spacing_v1", "charlm", "rules"):
        if g in groups:
            cols.append(np.load(FEAT / f"{g}_{split}.npy")); names += json.load(open(FEAT / f"{g}_names.json"))
    if "hand" in groups or "rel" in groups:
        H = np.load(FEAT / f"hand_{split}.npy"); hn = json.load(open(FEAT / "hand_names.json"))
        keep = [i for i, n in enumerate(hn) if (n.startswith(HAND_REL) and "rel" in groups)
                or (not n.startswith(HAND_REL) and "hand" in groups)]
        cols.append(H[:, keep]); names += [hn[i] for i in keep]
    if not cols:
        return None, []
    return np.hstack(cols).astype(np.float32), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--traits", default="both")
    ap.add_argument("--groups", default="ngram,spacing,spacing5,charlm,rules,hand,rel")
    ap.add_argument("--max_features", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target", default="mean", choices=["mean", "raters"],
                    help="mean: 두 채점자 평균 / raters: 채점자 점수 각각을 출력으로 (출력 2배, 예측 시 평균)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    traits = TRAITS if args.traits == "both" else args.traits.split(",")
    groups = set(args.groups.split(","))
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    tr, va, te = load("train"), load("val"), load("test")
    n = {s: len(d) for s, d in (("train", tr), ("val", va), ("test", te))}

    # ---- 희소 입력
    Xs = {}
    blocks = {s: [] for s in n}
    if "ngram" in groups:
        vec = CountVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, binary=True,
                              max_features=args.max_features, dtype=np.float32)
        blocks["train"].append(vec.fit_transform(tr.text))
        for s, d in (("val", va), ("test", te)):
            blocks[s].append(vec.transform(d.text))
    if "prompt" in groups:
        pv = CountVectorizer(analyzer="char", ngram_range=(2, 3), min_df=1, binary=True, dtype=np.float32)
        pv.fit(pd.concat([tr.text, tr.prompt + " " + tr.keywords.str.join(" ")]))
        for s, d in (("train", tr), ("val", va), ("test", te)):
            E = pv.transform(d.text); P = pv.transform(d.prompt + " " + d.keywords.str.join(" "))
            hit = E.multiply(P)                     # 지시문에도 있고 글에도 있는 n-gram
            # 지시문 n-gram을 얼마나 '덮었는가'를 n-gram 종류와 무관하게 요약: 덮은 비율 + 덮지 못한 비율
            cov = np.asarray(hit.sum(1)) / np.maximum(np.asarray(P.sum(1)), 1)
            blocks[s].append(sp.csr_matrix(np.hstack([cov, 1 - cov]).astype(np.float32)))
    for s in n:
        Xs[s] = sp.hstack(blocks[s]).tocsr().astype(np.float32) if blocks[s] else sp.csr_matrix((n[s], 1), dtype=np.float32)

    # ---- 밀집 입력
    Xd, names = {}, []
    D = {s: dense_block(groups, s) for s in n}
    names = D["train"][1]
    if D["train"][0] is not None:
        sc = StandardScaler().fit(D["train"][0])
        for s in n:
            Xd[s] = np.clip(sc.transform(D[s][0]), -6, 6).astype(np.float32)
    else:
        for s in n:
            Xd[s] = np.zeros((n[s], 1), np.float32)
    log(f"입력: 희소 {Xs['train'].shape[1]:,}, 밀집 {Xd['train'].shape[1]}  특성 {traits}  묶음 {sorted(groups)}")

    # ---- 목표
    mu = np.array([tr[t].mean() for t in traits], np.float32)
    if args.target == "mean":
        Y = np.stack([tr[t] for t in traits], 1).astype(np.float32) - mu
        K = len(traits)
    else:
        Y = np.hstack([raters(tr, t) for t in traits]).astype(np.float32) - np.repeat(mu, 2)
        K = 2 * len(traits)

    def to_traits(P):
        P = P if args.target == "mean" else P.reshape(len(P), len(traits), 2).mean(2)
        return P + mu

    rv = {t: raters(va, t) for t in traits}

    def val_score(P):
        P = to_traits(P)
        return float(np.mean([fit_cuts(P[:, k], rv[t], 1)[1] for k, t in enumerate(traits)]))

    preds = {"val": [], "test": []}
    hist = []
    for seed in range(args.seeds):
        m = ScorerMLP(Xs["train"].shape[1], Xd["train"].shape[1], K=K, H1=args.h1, seed=seed)
        h = m.fit(Xs["train"], Xd["train"], Y, epochs=args.epochs, lr=args.lr, wd=args.wd, drop=args.drop,
                  seed=seed, val=(Xs["val"], Xd["val"], val_score), log=log)
        hist.append(h)
        for s in preds:
            preds[s].append(to_traits(m.predict(Xs[s], Xd[s])))
        log(f"seed {seed}: best val {max(h):.4f} (epoch {int(np.argmax(h)) + 1})")

    res = {"args": vars(args), "features": names, "val_hist": hist}
    P = {s: np.mean(v, 0) for s, v in preds.items()}
    for s in P:
        np.save(out / f"{s}_raw.npy", P[s])
    cuts = {}
    for k, t in enumerate(traits):
        c, best = fit_cuts(P["val"][:, k], rv[t], 3)
        cuts[t] = c.tolist()
        res[f"val_qwk_round_{t}"] = qwk_cut(P["val"][:, k], rv[t], [1.5, 2.5, 3.5, 4.5])
        res[f"val_qwk_cuts_{t}"] = best
        log(f"{t}: val QWK 반올림 {res[f'val_qwk_round_{t}']:.4f} -> 임계값 보정 {best:.4f}  cuts {np.round(c, 2)}")
    res["cuts"] = cuts
    for s, d in (("val", va), ("test", te)):
        df = pd.DataFrame({"id": d.id})
        raw = pd.DataFrame({"id": d.id})
        for k, t in enumerate(traits):
            df[t] = apply_cuts(P[s][:, k], cuts[t])
            raw[t] = np.clip(P[s][:, k], 1, 5)
        df.to_csv(out / f"{args.name}_{s}.csv", index=False)
        raw.to_csv(out / f"{args.name}_{s}_raw.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log("done")


if __name__ == "__main__":
    main()
