"""test 평가(부트스트랩 CI), 짝지은 부트스트랩 비교, 라벨 노이즈·지시문 분석, 그림.

    python src/analyze.py   # -> runs/analysis/ (results.json, 표 CSV, 그림 PNG)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from common import ROOT, TRAITS, load, qwk, raters, score_subsets  # noqa: E402

OUT = ROOT / "runs" / "analysis"
RUNS = ROOT / "runs"
for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#a0aec0", "#00b894"

MODELS = {  # 보고서 이름: 예측 CSV
    "constant": RUNS / "baseline/constant_test.csv",
    "surface": RUNS / "baseline/surface_test.csv",
    "tfidf (기준선)": RUNS / "baseline/tfidf_test.csv",
    "full (제안)": RUNS / "full/full_test.csv",
    "full_v1 (초기판)": RUNS / "full_v1/full_test.csv",
    "single (따로)": None,  # single_exp + single_con
    "no_checkers": RUNS / "no_checkers/no_checkers_test.csv",
    "dense_only": RUNS / "dense_only/dense_only_test.csv",
    "ngram_only": RUNS / "ngram_only/ngram_only_test.csv",
    "no_prompt_info": RUNS / "no_prompt_info/no_prompt_info_test.csv",
    "plus_prompt": RUNS / "plus_prompt/plus_prompt_test.csv",
}


def load_pred(name, split="test"):
    if name == "single (따로)":
        a = RUNS / f"single_exp/single_exp_{split}.csv"; b = RUNS / f"single_con/single_con_{split}.csv"
        if not (a.exists() and b.exists()):
            return None
        return pd.read_csv(a).merge(pd.read_csv(b), on="id")
    p = MODELS[name]
    if split == "val":
        p = p.with_name(p.name.replace("_test", "_val"))
    return pd.read_csv(p) if p.exists() else None


def int_pred(df, gold, t):
    return np.clip(np.floor(df.set_index("id").loc[gold.id, t].to_numpy(float) + 0.5), 1, 5).astype(int)


def fqwk(a, b):
    """빠른 QWK (1–5 정수). sklearn cohen_kappa_score(weights='quadratic')와 같은 값."""
    O = np.bincount((a - 1) * 5 + (b - 1), minlength=25).reshape(5, 5).astype(float)
    w = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum()


def paired_boot(gold, pa, pb, t, n=1000, seed=0, mask=None):
    """같은 재표본에서 qwk(A) - qwk(B)의 분포."""
    r = raters(gold, t).astype(int)
    a, b = int_pred(pa, gold, t), int_pred(pb, gold, t)
    idx_all = np.arange(len(gold)) if mask is None else np.where(mask)[0]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.choice(idx_all, len(idx_all))
        d.append(np.mean([fqwk(a[i], r[i, j]) - fqwk(b[i], r[i, j]) for j in range(2)]))
    d = np.array(d)
    return {"diff": float(np.mean(d)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_le_0": float(np.mean(d <= 0))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    te, va, tr = load("test"), load("val"), load("train")
    res = {}

    # ---------- 1. test 평가 (+CI)
    rows = []
    preds = {}
    cached = (OUT / "test_scores.csv").exists() and "--rescore" not in sys.argv
    for name in MODELS:
        p = load_pred(name)
        if p is None or (isinstance(p, pd.DataFrame) and p.empty):
            print("skip", name); continue
        preds[name] = p
        if cached:
            continue
        nb = 1000 if name in ("tfidf (기준선)", "full (제안)", "single (따로)") else 200
        sc = score_subsets(te, p, n_boot=nb)
        for sub, d in sc.items():
            for t, m in d.items():
                rows.append({"model": name, "subset": sub, "trait": t, **m})
        print("scored", name, flush=True)
    if cached:
        T = pd.read_csv(OUT / "test_scores.csv")
    else:
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "test_scores.csv", index=False)
    # val 점수도
    vrows = []
    for name in preds:
        p = load_pred(name, "val")
        if p is None:
            continue
        for t, m in score_subsets(va, p)["all"].items():
            vrows.append({"model": name, "trait": t, "val_qwk": m["qwk"]})
    V = pd.DataFrame(vrows)
    V.to_csv(OUT / "val_scores.csv", index=False)

    # ---------- 2. 짝지은 부트스트랩: full 대 다른 모델
    comp = {}
    for other in preds:
        if other == "full (제안)":
            continue
        for t in TRAITS:
            comp[f"{other}|{t}|all"] = paired_boot(te, preds["full (제안)"], preds[other], t)
            if other in ("no_prompt_info", "plus_prompt", "tfidf (기준선)", "single (따로)"):
                comp[f"{other}|{t}|unseen"] = paired_boot(te, preds["full (제안)"], preds[other], t, mask=te.unseen.values)
    res["paired"] = comp
    print("paired done", flush=True)

    # ---------- 3. 라벨 노이즈: 채점자가 갈린 글
    raw = pd.read_csv(RUNS / "full/full_test_raw.csv").set_index("id").loc[te.id]
    noise = []
    for t in TRAITS:
        r = raters(te, t)
        gap = np.abs(r[:, 0] - r[:, 1])
        pr = raw[t].to_numpy()
        pi = int_pred(preds["full (제안)"], te, t)
        for g in (0, 1, 2):
            m = gap == g if g < 2 else gap >= 2
            if m.sum() < 5:
                continue
            noise.append({"trait": t, "gap": f"{g}" if g < 2 else "≥2", "n": int(m.sum()),
                          "mae_to_mean": float(np.mean(np.abs(pr[m] - te[t].values[m]))),
                          "pred_between": float(np.mean((pi[m] >= r[m].min(1)) & (pi[m] <= r[m].max(1)))),
                          "hit_r1": float(np.mean(pi[m] == r[m, 0])), "hit_r2": float(np.mean(pi[m] == r[m, 1])),
                          "hit_any": float(np.mean((pi[m] == r[m, 0]) | (pi[m] == r[m, 1])))})
    res["noise"] = noise
    # 모델-채점자 vs 채점자-채점자 (exact, adjacent)
    agree = []
    for t in TRAITS:
        r = raters(te, t).astype(int); pi = int_pred(preds["full (제안)"], te, t)
        agree.append({"trait": t, "human_exact": float(np.mean(r[:, 0] == r[:, 1])),
                      "model_exact": float(np.mean([(pi == r[:, j]).mean() for j in range(2)])),
                      "human_adj": float(np.mean(np.abs(r[:, 0] - r[:, 1]) <= 1)),
                      "model_adj": float(np.mean([(np.abs(pi - r[:, j]) <= 1).mean() for j in range(2)])),
                      "model_vs_r1": float(qwk(pi, r[:, 0])), "model_vs_r2": float(qwk(pi, r[:, 1])),
                      "human": float(qwk(r[:, 0], r[:, 1]))})
    res["agree"] = agree

    # ---------- 4. 채점자 쌍의 엄격도 (분석 전용 메타데이터)
    meta = pd.read_csv(ROOT / "data/meta.csv", dtype=str)
    sev = {}
    for name, d in (("train", tr), ("test", te)):
        x = d.merge(meta, on="id")
        x["pair"] = x.rater1 + "-" + x.rater2
        for t in TRAITS:
            g = x.groupby("pair")[t]
            between = np.average((g.mean() - x[t].mean()) ** 2, weights=g.size())
            sev[f"{name}|{t}"] = {"var_total": float(x[t].var()), "var_between_pairs": float(between),
                                  "share": float(between / x[t].var()), "n_pairs": int(x.pair.nunique())}
    # 쌍마다 모델 잔차(정답-예측)의 평균: train 쌍 엄격도가 test에서도 유지되는가?
    rv = pd.read_csv(RUNS / "full/full_val_raw.csv").merge(va[["id"] + TRAITS], on="id", suffixes=("_p", ""))
    rt = raw.reset_index().merge(te[["id"] + TRAITS + ["unseen"]], on="id", suffixes=("_p", ""))
    for d in (rv, rt):
        mm = d[["id"]].merge(meta, on="id", how="left")
        d["pair"] = (mm.rater1.astype(str) + "-" + mm.rater2.astype(str)).values
    oracle = {}
    for t in TRAITS:
        off = (rv[t] - rv[t + "_p"]).groupby(rv.pair).mean()  # val에서 추정한 쌍별 보정치
        cnt = rv.groupby("pair").size()
        off = off * cnt / (cnt + 20)                         # 표본이 적은 쌍은 0 쪽으로 수축
        adj = rt[t + "_p"] + rt.pair.map(off).fillna(0)
        cuts = json.load(open(RUNS / "full/result.json"))["cuts"][t]
        from common import apply_cuts, qwk_cut
        r = raters(te, t)
        oracle[t] = {"qwk_model": float(qwk_cut(rt[t + "_p"].values, r, cuts)),
                     "qwk_with_pair_offset": float(qwk_cut(adj.values, r, cuts))}
        res.setdefault("pair_offsets", {})[t] = off.round(3).to_dict()
    res["severity"] = sev
    res["pair_oracle"] = oracle

    # ---------- 5. 지시문별 성능 (test)
    pp = []
    for pid, g in te.groupby("prompt_id"):
        for t in TRAITS:
            r = raters(g, t).astype(int); pi = int_pred(preds["full (제안)"], g, t)
            pp.append({"prompt_id": pid, "subject": g.subject.iloc[0], "grade": g.grade.iloc[0], "unseen": bool(g.unseen.iloc[0]),
                       "trait": t, "n": len(g), "qwk": float(np.mean([qwk(pi, r[:, j]) for j in range(2)])),
                       "human": float(qwk(r[:, 0], r[:, 1])), "label_sd": float(g[t].std()),
                       "bias": float(np.mean(raw.loc[g.id, t].values - g[t].values))})
    P = pd.DataFrame(pp)
    P.to_csv(OUT / "per_prompt.csv", index=False)
    res["per_prompt_summary"] = P.groupby(["trait", "unseen"])[["qwk", "human", "label_sd", "bias"]].mean().round(3).reset_index().to_dict("records")
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    # ---------- 그림
    figs(T, V, res, te, tr, raw, P)
    print("done")


def figs(T, V, res, te, tr, raw, P):
    # F1: 주요 모델 test QWK (all/seen/unseen) + human
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    show = ["tfidf (기준선)", "single (따로)", "full (제안)"]
    cols = [GRAY, ORANGE, BLUE]
    for ax, t, title in zip(axes, TRAITS, ["expression_2 (어법)", "content_2 (구체성)"]):
        subs = ["all", "seen", "unseen"]
        x = np.arange(3)
        for k, (mname, c) in enumerate(zip(show, cols)):
            d = T[(T.model == mname) & (T.trait == t)].set_index("subset").loc[subs]
            err = np.vstack([d.qwk - d.qwk_lo, d.qwk_hi - d.qwk]) if "qwk_lo" in d else None
            ax.bar(x + (k - 1) * 0.25, d.qwk, 0.24, color=c, label=mname, yerr=err, capsize=2, error_kw={"lw": 0.8})
        h = T[(T.model == "full (제안)") & (T.trait == t)].set_index("subset").loc[subs].human
        ax.scatter(x, h, marker="_", s=900, color="black", zorder=5, label="채점자 간 (human)")
        ax.set_xticks(x, subs); ax.set_title(title); ax.set_ylim(0, 1); ax.set_ylabel("test QWK")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig1_test_qwk.png"); plt.close(fig)

    # F2: 띄어쓰기 검사기가 찾은 오류 수 vs expression 점수 (train, 교차 적합 특징)
    names = json.load(open(ROOT / "features/spacing_names.json"))
    F = np.load(ROOT / "features/spacing_train.npy")
    miss = np.expm1(F[:, names.index("sp_miss_cnt_log_0.95")]); extra = np.expm1(F[:, names.index("sp_extra_cnt_log_0.95")])
    lm = json.load(open(ROOT / "features/charlm_names.json")); G = np.load(ROOT / "features/charlm_train.npy")
    rare = np.expm1(G[:, lm.index("lm_cnt_p1e-3_log")])
    d = pd.DataFrame({"s": tr.expression_2.round().clip(1, 5).astype(int), "miss": miss, "extra": extra, "rare": rare})
    m = d.groupby("s").mean()
    se = d.groupby("s").sem()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for c, lab, col in (("miss", "붙여 쓴 곳 (띄어야 함)", BLUE), ("extra", "띄어 쓴 곳 (붙여야 함)", ORANGE), ("rare", "놀라운 글자 (p<0.001)", GREEN)):
        ax.errorbar(m.index, m[c], yerr=1.96 * se[c], marker="o", color=col, label=lab, capsize=2)
    ax.set_xlabel("expression_2 (두 채점자 평균, 반올림)"); ax.set_ylabel("글 한 편당 개수 (평균)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "fig2_selfsup_errors.png"); plt.close(fig)

    # F3: content_2 신호: 핵심어 사용, 길이
    hn = json.load(open(ROOT / "features/hand_names.json")); H = np.load(ROOT / "features/hand_train.npy")
    d = pd.DataFrame({"s": tr.content_2, "kw": H[:, hn.index("kw_cnt_log")], "len": np.expm1(H[:, hn.index("len_char_log")]),
                      "ex": H[:, hn.index("n_example_log")], "zl": H[:, hn.index("zlib_ratio")]})
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, c, lab, f in zip(axes, ["kw", "len", "zl"], ["핵심어 등장 횟수", "글자 수", "zlib 압축률 (낮을수록 반복)"],
                             [np.expm1, lambda x: x, lambda x: x]):
        g = d.groupby("s")[c]
        ax.errorbar(g.mean().index, f(g.mean()), yerr=1.96 * g.sem() if c != "kw" else None, marker="o", color=BLUE, capsize=2)
        ax.set_xlabel("content_2"); ax.set_title(lab, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig3_content_signals.png"); plt.close(fig)

    # F4: 채점자 점수 조합별 모델 예측 (content_2, test)
    r = raters(te, "content_2").astype(int)
    pr = raw["content_2"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    combos = [(a, b) for a in range(1, 6) for b in range(a, 6)]
    xs, ys, ns, labels = [], [], [], []
    for k, (a, b) in enumerate(combos):
        m = (np.minimum(r[:, 0], r[:, 1]) == a) & (np.maximum(r[:, 0], r[:, 1]) == b)
        if m.sum() < 15:
            continue
        xs.append(len(labels)); labels.append(f"{a},{b}"); ns.append(m.sum())
        q = np.percentile(pr[m], [25, 50, 75])
        ax.plot([len(labels) - 1] * 2, [q[0], q[2]], color=BLUE, lw=3, alpha=0.5)
        ax.plot(len(labels) - 1, q[1], "o", color=BLUE)
        ax.plot(len(labels) - 1, (a + b) / 2, "_", color="black", ms=14)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("두 채점자 점수 (낮은 쪽, 높은 쪽)"); ax.set_ylabel("모델 예측 (연속값)")
    ax.set_title("content_2: 점: 중앙값, 막대: 사분위, 검은 선: 두 채점자 평균", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig4_disagreement.png"); plt.close(fig)

    # F5: 입력 묶음 제거 실험 (test QWK all, unseen)
    abl = ["ngram_only", "no_checkers", "dense_only", "full_v1 (초기판)", "no_prompt_info", "plus_prompt", "single (따로)", "full (제안)"]
    abl = [a for a in abl if a in set(T.model)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, t in zip(axes, TRAITS):
        d = T[(T.trait == t)].set_index(["model", "subset"])
        y = np.arange(len(abl))
        ax.barh(y + 0.2, [d.loc[(a, "all"), "qwk"] for a in abl], 0.38, color=BLUE, label="all")
        ax.barh(y - 0.2, [d.loc[(a, "unseen"), "qwk"] for a in abl], 0.38, color=ORANGE, label="unseen")
        for yy, a in zip(y, abl):
            ax.text(d.loc[(a, "all"), "qwk"] + 0.005, yy + 0.2, f"{d.loc[(a, 'all'), 'qwk']:.3f}", va="center", fontsize=7)
            ax.text(d.loc[(a, "unseen"), "qwk"] + 0.005, yy - 0.2, f"{d.loc[(a, 'unseen'), 'qwk']:.3f}", va="center", fontsize=7)
        ax.set_yticks(y, abl, fontsize=8); ax.set_title(t); ax.set_xlabel("test QWK")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / "fig5_ablation.png"); plt.close(fig)

    # F6: 지시문별 QWK (seen vs unseen), content_2와 expression_2
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, t in zip(axes, TRAITS):
        d = P[P.trait == t]
        for u, c, lab in ((False, BLUE, "seen"), (True, ORANGE, "unseen")):
            x = d[d.unseen == u]
            ax.scatter(x.human, x.qwk, color=c, label=lab, s=18, alpha=0.8)
        lim = [min(d.human.min(), d.qwk.min()) - 0.05, 1]
        ax.plot(lim, lim, "--", color=GRAY, lw=0.8)
        ax.set_xlabel("지시문별 채점자 간 QWK"); ax.set_ylabel("지시문별 모델 QWK"); ax.set_title(t)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig6_per_prompt.png"); plt.close(fig)


if __name__ == "__main__":
    main()
