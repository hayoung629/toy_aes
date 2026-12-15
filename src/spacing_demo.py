"""띄어쓰기 검사기가 실제로 무엇을 잡는지 보여 주는 예시 (보고서 질문 1).
train의 만점(expression_2 = 5) 글 전체로 한 번 학습한 뒤, val 글에서 모델이 확신하는 불일치를 표시한다.
    python src/spacing_demo.py   # -> runs/analysis/spacing_examples.json
"""
import json
from collections import Counter

import numpy as np

from common import ROOT, load
from nn import SpacingMLP
from spacing import L, NB, R, build_vocab, essay_gaps, make_xy, windows


def mark(text, vocab, m, thr=0.95):
    ids, y = essay_gaps(text, vocab)
    p = m.predict(windows(ids, y))
    chars = [c for c in text if not c.isspace()]
    out, errs = [], []
    for i, c in enumerate(chars):
        out.append(c)
        if i < len(y):
            if y[i] == 0 and p[i] > thr:
                out.append("∨"); errs.append(("miss", "".join(chars[max(0, i - 2):i + 1]) + "|" + "".join(chars[i + 1:i + 3])))
            elif y[i] == 1 and p[i] < 1 - thr:
                out.append("⌒"); errs.append(("extra", "".join(chars[max(0, i - 2):i + 1]) + " " + "".join(chars[i + 1:i + 3])))
            elif y[i] == 1:
                out.append(" ")
    return "".join(out), errs


def main():
    tr, va = load("train"), load("val")
    vocab = build_vocab(tr.text)
    sel = tr[tr.expression_2 >= 5]
    X, y, _ = make_xy(sel.text.tolist(), vocab)
    m = SpacingMLP(len(vocab) + 2, W=L + R, n_extra=2 * NB, seed=7).fit(X, y, epochs=3, log=print)
    ex = []
    for s in (1.0, 2.0, 5.0):
        for t in va[va.expression_2 == s].text.head(2):
            txt, e = mark(t, vocab, m)
            ex.append({"score": s, "marked": txt[:260], "errors": e[:8]})
    # val 전체에서 가장 흔한 탐지 패턴
    cnt = Counter()
    for t in va[va.expression_2 <= 2].text:
        for kind, ctx in mark(t, vocab, m)[1]:
            cnt[(kind, ctx.split("|")[-1][:1] if kind == "miss" else ctx.split(" ")[-1][:1])] += 1
    out = ROOT / "runs/analysis"; out.mkdir(parents=True, exist_ok=True)
    (out / "spacing_examples.json").write_text(json.dumps({"examples": ex, "top": [[list(k), v] for k, v in cnt.most_common(15)]}, ensure_ascii=False, indent=1))
    for e in ex:
        print(e["score"], e["marked"][:200])
    print(cnt.most_common(15))


if __name__ == "__main__":
    main()
