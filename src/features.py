"""손으로 설계한 밀집 특징: 길이·반복·구체성 표지·지시문 관련성·학년/과목.

    python src/features.py   # -> features/hand_{train,val,test}.npy, features/hand_names.json

지시문 상대 특징(prompt-relative)은 같은 지시문 글들의 '본문'(정답 아님)만으로 만든다.
train/val/test의 글을 지시문별로 모아 길이의 평균·표준편차를 구하고 z-점수를 낸다.
"""
import json
import re
import zlib
from collections import Counter

import numpy as np
import pandas as pd

from common import ROOT, load

OUT = ROOT / "features"
EXAMPLE = re.compile(r"예를 들(어|면)|예컨대|가령|예시|예로|사례|처럼|와 같이|과 같이|등의|등이|등을")
ENUM = re.compile(r"첫째|둘째|셋째|첫 ?번째|두 ?번째|세 ?번째|또한|그리고|뿐만 아니라|마지막으로|다음으로")
CAUSE = re.compile(r"왜냐하면|때문|따라서|그러므로|그래서|그 결과|이로 인해|덕분")
UNIT = re.compile(r"\d+\s*(%|퍼센트|년|월|일|원|명|개|km|m|cm|kg|g|도|배|세기|시간|분)")
PROPER = re.compile(r"[가-힣]+(시|도|군|구|국|강|산|왕|대왕|조선|고려|신라|백제|고구려)\b")
QUOTE = re.compile(r"[\"'“”‘’「」]")
HEDGE = re.compile(r"것 같다|것같다|생각한다|생각합니다|좋겠다|좋을 것")
SUBJ = ["국어", "사회", "과학", "수학"]
GRADE = ["초5", "초6", "중1", "중2", "중3"]
LEVEL = ["하", "중", "상"]


def sents(t):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", t) if x.strip()]


def ngrams(s, n=3):
    s = s.replace(" ", "")
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def kw_variants(k):
    out = [k]
    m = re.match(r"(.*?)\((.*)\)", k)
    if m:
        out = [m.group(1).strip()] + [x.strip() for x in m.group(2).split(",")]
    return [x for x in out if x]


def one(row):
    t = row.text
    ss = sents(t) or [t]
    words = t.split()
    nw = max(len(words), 1)
    ns = len(ss)
    g3 = [ngrams(s) for s in ss]
    sims = [len(a & b) / max(len(a | b), 1) for i, a in enumerate(g3) for b in g3[i + 1:]]
    raw = t.encode("utf-8")
    wb = list(zip(words, words[1:]))
    kws = row.keywords or []
    kw_hit = [any(v in t for v in kw_variants(k)) for k in kws]
    kw_cnt = sum(t.count(v) for k in kws for v in kw_variants(k))
    pg, eg = ngrams(row.prompt), ngrams(t)
    content_words = [w for w in words if len(w) >= 2]
    novel = len({w[:2] for w in content_words} - {w[:2] for w in row.prompt.split()})
    f = {
        "len_char_log": np.log1p(len(t)), "len_word_log": np.log1p(nw), "n_sent_log": np.log1p(ns),
        "chars_per_sent": len(t) / ns / 50, "chars_per_word": len(t.replace(" ", "")) / nw,
        "ttr_word": len(set(words)) / nw, "ttr_word2": len(set(wb)) / max(len(wb), 1),
        "dup_sent_ratio": 1 - len(set(ss)) / ns,
        "sent_sim_max": max(sims, default=0), "sent_sim_mean": float(np.mean(sims)) if sims else 0,
        "zlib_ratio": len(zlib.compress(raw, 9)) / max(len(raw), 1),
        "top_word_share": Counter(words).most_common(1)[0][1] / nw if words else 0,
        "n_digit_log": np.log1p(len(re.findall(r"\d+", t))), "n_unit_log": np.log1p(len(UNIT.findall(t))),
        "n_example_log": np.log1p(len(EXAMPLE.findall(t))), "n_enum_log": np.log1p(len(ENUM.findall(t))),
        "n_cause_log": np.log1p(len(CAUSE.findall(t))), "n_proper_log": np.log1p(len(PROPER.findall(t))),
        "n_quote_log": np.log1p(len(QUOTE.findall(t))), "n_paren_log": np.log1p(t.count("(")),
        "n_comma_rate": t.count(",") / ns, "n_hedge_log": np.log1p(len(HEDGE.findall(t))),
        "n_latin_log": np.log1p(len(re.findall(r"[A-Za-z]+", t))),
        "n_newline_log": np.log1p(t.count("\n")), "double_space": np.log1p(t.count("  ")),
        "no_final_period": float(not t.rstrip().endswith((".", "!", "?"))),
        "polite_ending": sum(s.endswith(("니다.", "요.")) for s in ss) / ns,
        "kw_cover": float(np.mean(kw_hit)) if kws else 0, "kw_cnt_log": np.log1p(kw_cnt),
        "prompt_sim": len(pg & eg) / max(len(pg | eg), 1), "prompt_copy": len(pg & eg) / max(len(eg), 1),
        "novel_words_log": np.log1p(novel),
    }
    for s in SUBJ: f["subj_" + s] = float(row.subject == s)
    for g in GRADE: f["grade_" + g] = float(row.grade == g)
    for lv in LEVEL: f["level_" + lv] = float(row.level == lv)
    return f


def main():
    dfs = {s: load(s) for s in ("train", "val", "test")}
    feats = {s: pd.DataFrame([one(r) for r in d.itertuples()]) for s, d in dfs.items()}
    # 지시문 상대 특징: 글 본문만으로 지시문별 평균·표준편차
    allf = pd.concat([feats[s].assign(prompt_id=dfs[s].prompt_id.values) for s in feats])
    rel = ["len_char_log", "n_sent_log", "kw_cnt_log", "novel_words_log", "n_digit_log", "n_example_log", "zlib_ratio"]
    g = allf.groupby("prompt_id")[rel].agg(["mean", "std"])
    for s, F in feats.items():
        pid = dfs[s].prompt_id.values
        for c in rel:
            mu, sd = g[(c, "mean")].reindex(pid).values, g[(c, "std")].reindex(pid).values
            F["rel_" + c] = (F[c].values - mu) / (sd + 1e-6)
    OUT.mkdir(exist_ok=True)
    for s, F in feats.items():
        np.save(OUT / f"hand_{s}.npy", F.to_numpy(np.float32))
    names = list(feats["train"].columns)
    (OUT / "hand_names.json").write_text(json.dumps(names, ensure_ascii=False))
    tr = dfs["train"]
    print(pd.DataFrame({t: [np.corrcoef(feats["train"][c], tr[t])[0, 1] for c in names] for t in ("expression_2", "content_2")},
                       index=names).round(3).to_string())


if __name__ == "__main__":
    main()
