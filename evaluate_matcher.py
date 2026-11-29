"""사전 중심 변환기 성능 측정.

두 가지를 따로 잰다.
  재현율  철자 변이를 얼마나 잡아내는가  (사전의 신조어에 인위적 변이를 가해 측정)
  오탐률  바꾸면 안 되는 문장을 건드리는가 (실제 표준어 문장 말뭉치로 측정)

이 둘은 맞바꿈 관계다. 퍼지 매칭을 세게 할수록 재현율은 오르고 오탐도 는다.

    python evaluate_matcher.py
    python evaluate_matcher.py --real_csv <표준어문장이있는csv>
"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matcher import Converter, CHO, JUNG, load_lexicon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def variants(rng):
    """규칙이 '예상하지 못한' 변이까지 포함한 8종."""
    def drop_jong(w):           # 자모 분리: 추 -> ㅊㅜ
        c = ord(w[-1]) - 0xAC00
        return w if not (0 <= c < 11172) else w[:-1] + CHO[c // 588] + JUNG[(c % 588) // 28]

    def typo(w):                # 오타 1글자 (모음 한 칸 이동)
        i = rng.randrange(len(w)); c = ord(w[i]) - 0xAC00
        if not (0 <= c < 11172):
            return w
        v = (c % 588) // 28
        return w[:i] + chr(0xAC00 + c - v * 28 + ((v + 1) % 21) * 28) + w[i + 1:]

    return {
        "원형 그대로": lambda w: w,
        "띄어쓰기": lambda w: w[0] + " " + w[1:],
        "끝 글자 반복": lambda w: w + w[-1] * rng.randint(1, 2),
        "가운데 반복": lambda w: (lambda i: w[:i + 1] + w[i] + w[i + 1:])(rng.randrange(len(w) - 1)),
        "점 삽입": lambda w: w[0] + "." + w[1:],
        "자모 분리": drop_jong,
        "오타 1글자": typo,
        "글자 누락": lambda w: (lambda i: w[:i] + w[i + 1:])(rng.randrange(len(w))),
    }


def measure_recall(conv, rng, min_len=3):
    lex = conv.lex
    names = [s for s in lex if len(s) >= min_len]
    rows = []
    for name, fn in variants(rng).items():
        ok = 0
        for s in names:
            v = fn(s)
            res, hits = conv.convert(f"어제 {v} 했어", detail=True)
            ok += any(h["slang"] == s for h in hits)
        rows.append((name, 100 * ok / len(names)))
    return rows, len(names)


def measure_fp(conv, sents):
    """바꾸면 안 되는 문장을 바꾼 비율."""
    bad = []
    for s in sents:
        res, hits = conv.convert(s, detail=True)
        if hits:
            bad.append((s, hits))
    return bad


def load_clean_sents(real_csv, exact_conv, limit=12000):
    """신조어가 전혀 없는 표준어 문장만 모은다."""
    sents = []
    if real_csv and os.path.exists(real_csv):
        import pandas as pd
        df = pd.read_csv(real_csv)
        cols = [c for c in ("normal_question", "normal_answer") if c in df.columns]
        sents += [t for c in cols for t in df[c] if isinstance(t, str)]
    with open(os.path.join(HERE, "data", "carriers.txt"), encoding="utf-8") as f:
        sents += [l.strip() for l in f if l.strip()]
    out = []
    for s in sents:
        if 8 <= len(s) <= 120 and not exact_conv.convert(s, detail=True)[1]:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_csv", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    lex = load_lexicon()

    exact_only = Converter(lexicon=lex, fuzzy=False)
    sents = load_clean_sents(a.real_csv, exact_only)
    print(f"사전 {len(lex)}개 · 오탐 검사용 표준어 문장 {len(sents):,}개\n")

    configs = [
        ("완전일치만", dict(fuzzy=False)),
        ("퍼지 (블록리스트 없음)", dict(fuzzy=True, blocklist=set())),
        ("퍼지 + 블록리스트", dict(fuzzy=True)),
    ]
    results = {}
    for label, kw in configs:
        conv = Converter(lexicon=lex, **kw)
        rec, n = measure_recall(conv, random.Random(a.seed))
        bad = measure_fp(conv, sents)
        results[label] = (rec, bad, n)

    names = [r[0] for r in results[configs[0][0]][0]]
    print(f"{'변이 종류':14s}" + "".join(f"{lbl:>22s}" for lbl, _ in configs))
    for i, nm in enumerate(names):
        row = "".join(f"{results[lbl][0][i][1]:>21.1f}%" for lbl, _ in configs)
        print(f"{nm:14s}{row}")
    print(f"\n{'오탐률':14s}" + "".join(
        f"{100*len(results[lbl][1])/max(len(sents),1):>21.2f}%" for lbl, _ in configs))
    print(f"{'오탐 건수':14s}" + "".join(f"{len(results[lbl][1]):>21d}" for lbl, _ in configs))

    bad = results["퍼지 + 블록리스트"][1]
    if bad:
        print("\n남은 오탐 예시")
        for s, h in bad[:8]:
            print(f"  {h[0]['stem']} -> {h[0]['slang']}  |  {s[:50]}")


if __name__ == "__main__":
    main()
