"""규칙 기반 어법 검사기 (한글 맞춤법의 자주 틀리는 띄어쓰기·표기 규칙을 정규식으로).
질문 1의 '맞춤법 검사기' 역할. 규칙별 위반 횟수를 특징으로 낸다.

    python src/rules.py   # -> features/rules_{train,val,test}.npy, features/rules_names.json
"""
import json
import re

import numpy as np

from common import ROOT, load

H = "[가-힣]"
RULES = {
    # 보조 용언·의존 명사는 띄어 쓴다
    "aux_ya_handa": rf"{H}(야|어|아)(한다|했|하는|할|합니|해야|하며|하고|하기|하지)",   # 지켜져야한다
    "aux_sipda": rf"{H}(고)(싶|있었|있다|있는|있습)",                                     # 하고싶다
    "aux_hada_feel": rf"(싶어|좋아|싫어|슬퍼|기뻐)(한다|하는|하기|했)",                  # 싶어한다 (붙여야 맞음 → 정답 표지)
    "dep_su": rf"{H}(을|ㄹ|할|될|볼|갈|올|줄|일|있을|없을)?수(있|없|도|가|는|밖)",       # 할수있다
    "dep_geot": rf"{H}(는|은|ㄴ|던|을)것(이|은|을|도|만|과|처럼)",                      # 하는것이
    "dep_ttae": rf"{H}(ㄹ|을|할|갈|볼|될|올|쓸|먹을|있을)때",                            # 할때
    "dep_mankeum": rf"{H}(한|는|은|을|할)(만큼|뿐|대로|듯)",                            # 소중한만큼
    "dep_jul_ji": rf"{H}(ㄴ|은|는|한|할|을)(지|줄|데)\s",                               # 한지 (모호)
    "counter_beonjjae": r"(첫|두|세|네|다섯)번째",                                       # 첫번째
    "counter_gaji": r"(한|두|세|네|다섯|여러)가지",                                       # 네가지
    "counter_beon": r"(한|두|세|네)번",                                                   # 한번 (모호)
    # 붙여 써야 하는 것
    "split_ttae": r"(이|그|저) 때(?![문])",                                               # 이 때 → 이때
    "split_sikida": rf"{H}{H} (시키|시켜|시킨|되어|되었|되는|된다|됩니|되면|되고|되지|받는|받아|하는|한다|했다|하여|하고)",  # 확산 시킬
    "split_su_bakke": r"수 밖에",                                                         # 수 밖에 → 수밖에
    "split_surok": r"(ㄹ|을|할|될|갈) 수록",                                              # 할 수록
    "split_an_doe": r"안 되(?!어)",                                                       # (맞음일 수 있음)
    "an_doe_attached": r"안되(다|는|요|며|고|어|었|게|서)",                               # 안되는 → 안 되는
    # 표기
    "eun_neun_after_vowel": rf"[가-힣](는|은)는",                                         # 교통수단는류 (근사)
    "repeat_punct": r"[.!?,]{2,}|\s[.,]",
    "missing_space_after_punct": r"[.,][가-힣]",
    "double_space": r"  +",
    "ellipsis_chars": r"ㅋ|ㅎㅎ|ㅠ|ㅜ",
    "jamo": r"[ㄱ-ㅎㅏ-ㅣ]",
}
NAMES = [f"rule_{k}" for k in RULES] + ["rule_total_log", "rule_total_rate"]
RX = {k: re.compile(v) for k, v in RULES.items()}


def feats(text):
    c = [len(r.findall(text)) for r in RX.values()]
    wrong = sum(v for k, v in zip(RULES, c) if k not in ("aux_hada_feel", "split_an_doe", "dep_jul_ji", "counter_beon", "split_sikida"))
    return [np.log1p(x) for x in c] + [np.log1p(wrong), wrong / max(len(text.split()), 1)]


def main():
    for s in ("train", "val", "test"):
        d = load(s)
        np.save(ROOT / f"features/rules_{s}.npy", np.array([feats(t) for t in d.text], np.float32))
    (ROOT / "features/rules_names.json").write_text(json.dumps(NAMES))
    tr = load("train"); F = np.load(ROOT / "features/rules_train.npy")
    for i, n in enumerate(NAMES):
        print(f"{n:30} mean {np.expm1(F[:, i]).mean():.3f}  r_exp {np.corrcoef(F[:, i], tr.expression_2)[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
