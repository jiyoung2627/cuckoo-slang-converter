"""깨끗한 병렬 코퍼스(신조어 문장 -> 표준어 문장) 생성기.

원칙 1. 정답(target)은 '신조어 구간'만 표준어로 바꾼다.
        ㅋㅋ 삭제, 근데->그런데 같은 부수 변경은 하지 않는다.
원칙 2. 조사는 바뀐 표준어의 받침으로 다시 계산한다. (오운완'을' -> 오늘 운동 완료'를')
원칙 3. 문맥을 '조합'으로 만든다.
        신조어를 담은 절(clause) 1개 + 그 앞뒤에 붙는 평범한 문장(carrier) 1개.
        clause 45개 x carrier 130개 x 앞/뒤 = 1만 개 이상의 서로 다른 문맥.
        문맥이 적으면 모델이 문맥 자체를 암기해 버려서, 새 문맥에서 통째로 무너진다.
원칙 4. clause와 carrier를 '둘 다' hold-out 해서 테스트 문맥은 양쪽 모두 처음 보는 것으로 만든다.

사용:
    python build_data.py
    python build_data.py --real_csv <기존데이터>.csv     # 실제 문장도 섞기(선택)
"""
import argparse, csv, os, random, re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SLOT = re.compile(r"\{([XY])(?::([^}]*))?\}")

PREFIXES = ["", "", "", "", "ㅋㅋㅋ ", "아 진짜 ", "헐 ", "근데 ", "야 ", "와 ", "오 ", "솔직히 ", "ㅇㅇ "]
SUFFIXES = ["", "", "", "", "ㅋㅋ", "ㅋㅋㅋㅋ", "ㅠㅠ", "!!", "~", "...", ";;", "ㅎㅎ"]


# ---------------------------------------------------------------- 한글 조사 처리
def has_batchim(ch):
    c = ord(ch) - 0xAC00
    return 0 <= c < 11172 and c % 28 != 0


def is_rieul(ch):
    c = ord(ch) - 0xAC00
    return 0 <= c < 11172 and c % 28 == 8


def josa(word, pair):
    """pair = '이/가' 처럼 (받침 있을 때)/(없을 때)."""
    a, b = pair.split("/")
    ch = word[-1]
    if a.startswith("으로"):
        return a if (has_batchim(ch) and not is_rieul(ch)) else b
    return a if has_batchim(ch) else b


# ---------------------------------------------------------------- 철자 변이
def make_variant(word, rng):
    """띄어쓰기 삽입 또는 마지막 글자 늘이기. 사전 완전일치 규칙은 이걸 못 잡는다."""
    if len(word) >= 3 and rng.random() < 0.5:
        i = rng.randint(1, len(word) - 1)
        return word[:i] + " " + word[i:]
    return word + word[-1] * rng.randint(1, 2)


# ---------------------------------------------------------------- 절(clause) 렌더링
def render_clause(clause, entries, rng, variant=False, identity=False):
    """반환: src절, tgt절, 정답 표준어 구간 목록."""
    src, tgt, spans = [], [], []
    pos = 0
    for m in SLOT.finditer(clause):
        lit = clause[pos:m.start()]
        src.append(lit); tgt.append(lit)
        slang, std = entries[m.group(1)]
        pair = m.group(2)
        if identity:                                    # 이미 표준어 -> 그대로 두어야 함
            j = josa(std, pair) if pair else ""
            src.append(std + j); tgt.append(std + j)
        else:
            sw = make_variant(slang, rng) if variant else slang
            src.append(sw + (josa(slang, pair) if pair else ""))
            tj = josa(std, pair) if pair else ""
            tgt.append(std + tj)
            spans.append(std + tj)
        pos = m.end()
    src.append(clause[pos:]); tgt.append(clause[pos:])
    return "".join(src), "".join(tgt), spans


def wrap(src_c, tgt_c, carrier, rng):
    """절 앞이나 뒤에 평범한 문장을 붙이고, 말머리/말꼬리 노이즈를 더한다."""
    r = rng.random()
    if carrier is None or r < 0.30:
        s, t = src_c, tgt_c
    elif r < 0.65:
        s, t = carrier + " " + src_c, carrier + " " + tgt_c
    else:
        s, t = src_c + " " + carrier, tgt_c + " " + carrier
    p, q = rng.choice(PREFIXES), rng.choice(SUFFIXES)
    return p + s + q, p + t + q


# ---------------------------------------------------------------- 실제 문장 채굴(선택)
JOSA_ALT = ["이라고", "라고", "이라는", "라는", "이잖아", "잖아", "이에요", "예요", "으로", "이랑",
            "이란", "이야", "이", "가", "을", "를", "은", "는", "과", "와", "로", "랑", "란", "야"]
JOSA_FIX = ["도", "만", "의", "에서", "에", "한테", "까지", "부터", "보다", "처럼", "마다"]
ALT_PAIRS = {
    "이라고": "이라고/라고", "라고": "이라고/라고", "이라는": "이라는/라는", "라는": "이라는/라는",
    "이잖아": "이잖아/잖아", "잖아": "이잖아/잖아", "이에요": "이에요/예요", "예요": "이에요/예요",
    "으로": "으로/로", "로": "으로/로", "이랑": "이랑/랑", "랑": "이랑/랑", "이란": "이란/란", "란": "이란/란",
    "이야": "이야/야", "야": "이야/야", "이": "이/가", "가": "이/가", "을": "을/를", "를": "을/를",
    "은": "은/는", "는": "은/는", "과": "과/와", "와": "과/와",
}


def slang_pattern(names):
    j = "|".join(sorted(set(JOSA_ALT + JOSA_FIX), key=len, reverse=True))
    return re.compile(r"(?<![가-힣A-Za-z0-9])(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
                      + r")(" + j + r")?(?![가-힣])")


def mine_real(lex, texts, max_len=70):
    """실제 문장에서 신조어가 '정확히 1번' 나오는 것만 골라 그 구간만 치환한다."""
    pat = slang_pattern(lex)
    out = []
    for t in texts:
        if not isinstance(t, str) or not (6 <= len(t) <= max_len):
            continue
        ms = list(pat.finditer(t))
        if len(ms) != 1:
            continue
        m = ms[0]
        slang, jo = m.group(1), m.group(2) or ""
        std = lex[slang]
        new_j = josa(std, ALT_PAIRS[jo]) if jo in ALT_PAIRS else jo
        out.append((t, t[:m.start()] + std + new_j + t[m.end():], [std + new_j], slang))
    return out


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--real_csv", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "parallel.csv"))
    a = ap.parse_args()
    rng = random.Random(a.seed)

    lex, kinds = {}, {}
    with open(os.path.join(HERE, "data", "lexicon.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lex[r["slang"]] = r["standard"]; kinds[r["slang"]] = r["kind"]
    clauses = {"N": [], "F": [], "D": []}
    with open(os.path.join(HERE, "data", "frames.tsv"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                k, c = line.split("\t"); clauses[k].append(c)
    with open(os.path.join(HERE, "data", "carriers.txt"), encoding="utf-8") as f:
        carriers = [l.strip() for l in f if l.strip()]

    def split_list(lst, frac):
        l = lst[:]; rng.shuffle(l); k = max(1, int(len(l) * frac))
        return l[k:], l[:k]

    # --- 세 축을 모두 hold-out: 신조어 / 절 / 평범한 문장
    names = sorted(lex); rng.shuffle(names)
    hold_s = [n for n in names if kinds[n] == "N"][:10] + [n for n in names if kinds[n] == "F"][:1]
    seen_s = [n for n in names if n not in hold_s]
    seen_N = [n for n in seen_s if kinds[n] == "N"]; seen_F = [n for n in seen_s if kinds[n] == "F"]
    hold_N = [n for n in hold_s if kinds[n] == "N"]; hold_F = [n for n in hold_s if kinds[n] == "F"]
    trC, teC = {}, {}
    for k in clauses:
        trC[k], teC[k] = split_list(clauses[k], 0.25)
    trW, teW = split_list(carriers, 0.25)

    rows = []

    def emit(split, src, tgt, spans, slangs, origin, variant=False):
        rows.append(dict(src=src, tgt=tgt, split=split, slang="|".join(slangs),
                         tgt_spans="|".join(spans), origin=origin, variant=int(variant)))

    def one(split, slang_pool, clause_pool, carrier_pool, variant_p=0.0, origin="synthetic"):
        kind = "N" if (rng.random() < 0.85 or not [s for s in slang_pool if kinds[s] == "F"]) else "F"
        pool = [s for s in slang_pool if kinds[s] == kind] or slang_pool
        s = rng.choice(pool); c = rng.choice(clause_pool[kind])
        v = rng.random() < variant_p
        sc, tc, sp = render_clause(c, {"X": (s, lex[s])}, rng, variant=v)
        src, tgt = wrap(sc, tc, rng.choice(carrier_pool) if carrier_pool else None, rng)
        emit(split, src, tgt, sp, [s], origin, v)

    def double(split, slang_pool, clause_pool, carrier_pool, variant_p=0.0):
        x, y = rng.sample(slang_pool, 2); c = rng.choice(clause_pool["D"])
        v = rng.random() < variant_p
        sc, tc, sp = render_clause(c, {"X": (x, lex[x]), "Y": (y, lex[y])}, rng, variant=v)
        src, tgt = wrap(sc, tc, rng.choice(carrier_pool) if carrier_pool else None, rng)
        emit(split, src, tgt, sp, [x, y], "synthetic_double", v)

    def identity(split, slang_pool, clause_pool, carrier_pool):
        """바꿀 것이 없는 문장. (a) 평범한 문장만 (b) 이미 표준어로 풀어 쓴 문장"""
        if rng.random() < 0.35:
            t = rng.choice(carrier_pool)
            if rng.random() < 0.4:
                t = t + " " + rng.choice(carrier_pool)
            p, q = rng.choice(PREFIXES), rng.choice(SUFFIXES)
            emit(split, p + t + q, p + t + q, [], [], "identity_plain"); return
        kind = "N" if rng.random() < 0.85 else "F"
        pool = [s for s in slang_pool if kinds[s] == kind] or slang_pool
        s = rng.choice(pool); c = rng.choice(clause_pool[kind])
        sc, tc, _ = render_clause(c, {"X": (s, lex[s])}, rng, identity=True)
        src, tgt = wrap(sc, tc, rng.choice(carrier_pool), rng)
        emit(split, src, tgt, [], [], "identity_standard")

    # --- 학습 (단일 70% / 2개 12% / 변이 포함 / 항등 18%)
    for i in range(a.n_train):
        r = rng.random()
        if r < 0.70:
            one("train", seen_s, trC, trW, variant_p=0.25)
        elif r < 0.82:
            double("train", seen_s, trC, trW, variant_p=0.2)
        else:
            identity("train", seen_s, trC, trW)
    # --- dev: 학습과 같은 분포 (학습이 잘 되는지 확인용)
    for _ in range(400):
        one("dev", seen_s, trC, trW, variant_p=0.25)
    for _ in range(100):
        identity("dev", seen_s, trC, trW)
    # --- dev_new: 처음 보는 절 + 처음 보는 문장 (모델 선택은 이쪽으로 한다)
    for _ in range(400):
        one("dev_new", seen_s, teC, teW, variant_p=0.25)
    for _ in range(100):
        identity("dev_new", seen_s, teC, teW)

    # --- 테스트: 문맥(절+문장)은 전부 처음 보는 것
    for _ in range(600):
        one("test_seen", seen_s, teC, teW)
    for _ in range(600):
        one("test_variant", seen_s, teC, teW, variant_p=1.0)
    for _ in range(600):
        one("test_unseen", hold_s, teC, teW)
    for _ in range(300):
        double("test_double", seen_s, teC, teW)
    for _ in range(300):
        identity("test_identity", seen_s, teC, teW)

    # --- 실제 문장(선택)
    if a.real_csv:
        import pandas as pd
        df = pd.read_csv(a.real_csv)
        texts = [t for col in ("question", "answer") if col in df for t in df[col]]
        mined = mine_real(lex, texts)
        seen_set = set()
        mined = [m for m in mined if not (m[0] in seen_set or seen_set.add(m[0]))]
        rng.shuffle(mined)
        cnt = Counter(); kept = []
        for m in mined:
            if cnt[m[3]] < 30:
                cnt[m[3]] += 1; kept.append(m)
        for i, (s, t, sp, sl) in enumerate(kept):
            split = "test_unseen_real" if sl in hold_s else ("train" if i % 10 < 8 else ("dev" if i % 10 == 8 else "test_real"))
            emit(split, s, t, sp, [sl], "mined_real")
        print(f"[real] 채굴 {len(mined)} -> 사용 {len(kept)}문장, 신조어 {len(cnt)}종")

    rng.shuffle(rows)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("hold-out 신조어:", hold_s)
    print(f"절: 학습 {sum(len(v) for v in trC.values())} / 테스트 {sum(len(v) for v in teC.values())}",
          f"| 평범한 문장: 학습 {len(trW)} / 테스트 {len(teW)}")
    print("split별 문장 수:", dict(sorted(Counter(r["split"] for r in rows).items())))
    import statistics
    print("src 길이 평균/최대:", round(statistics.mean(len(r['src']) for r in rows), 1),
          max(len(r['src']) for r in rows))
    print("저장:", a.out)


if __name__ == "__main__":
    main()
