"""사전 중심 신조어 변환기 (신경망 없음).

설계 원칙
---------
seq2seq는 문장 전체를 한 글자씩 '다시 써내려간다'. 그래서 바꿀 필요가 없는 부분까지
틀릴 수 있다. 여기서는 반대로 간다.

    신조어 구간만 찾아서 그 자리만 교체한다. 나머지 글자는 원본 문자열 그대로 둔다.

그러면 "복사"가 학습 결과가 아니라 구조적으로 보장된다. 틀릴 수 있는 지점은
"신조어를 찾았는가" 하나로 줄어든다.

철자 변이 흡수
--------------
  1) 음절 축약   만렙렙렙 -> 만렙        (연속으로 반복된 글자를 하나로)
  2) 자모 분해   오운완 -> ㅇㅗㅇㅜㄴㅇㅘㄴ  (초/중/종성으로 쪼갬)
  3) 자모 축약   연속 중복 자모 제거
  4) 편집거리    자모 1~2개 차이까지 같은 말로 인정 (오타, 자모 분리)

오탐(엉뚱한 단어를 신조어로 오인) 억제
--------------------------------------
  * 짧은 후보는 퍼지 매칭 금지 (자모 6개 미만)
  * 첫 자음이 다르면 후보에서 제외
  * 표준어 빈출 단어 블록리스트에 있으면 퍼지 매칭 금지 (완전일치는 허용)
  * 길이 차이가 크면 제외
"""
import csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

# 받침 유무에 따라 형태가 달라지는 조사
ALT_PAIRS = {
    "이라고": "이라고/라고", "라고": "이라고/라고", "이라는": "이라는/라는", "라는": "이라는/라는",
    "이라서": "이라서/라서", "라서": "이라서/라서", "이라며": "이라며/라며", "라며": "이라며/라며",
    "이라": "이라/라", "라": "이라/라",
    "이잖아": "이잖아/잖아", "잖아": "이잖아/잖아", "이에요": "이에요/예요", "예요": "이에요/예요",
    "이야": "이야/야", "야": "이야/야", "이다": "이다/다", "이란": "이란/란", "란": "이란/란",
    "으로": "으로/로", "로": "으로/로", "이랑": "이랑/랑", "랑": "이랑/랑",
    "이": "이/가", "가": "이/가", "을": "을/를", "를": "을/를", "은": "은/는", "는": "은/는",
    "과": "과/와", "와": "과/와",
    # 서술격 조사 '이다'의 활용형. 표제어와 표준어 모두 명사(구)라서
    # 받침 규칙만 지키면 그대로 이어 붙여도 문장이 성립한다.
    # (용언 활용형 '했어/하게'는 넣지 않는다. 명사구에 붙으면 비문이 된다)
    "이다": "이다/다", "다": "이다/다",
    "이었어": "이었어/였어", "였어": "이었어/였어",
    "이었어요": "이었어요/였어요", "였어요": "이었어요/였어요",
    "이었다": "이었다/였다", "였다": "이었다/였다",
    "이었는데": "이었는데/였는데", "였는데": "이었는데/였는데",
    "이었대": "이었대/였대", "였대": "이었대/였대",
    "이었지": "이었지/였지", "였지": "이었지/였지",
    "이었습니다": "이었습니다/였습니다", "였습니다": "이었습니다/였습니다",
    "이네": "이네/네", "네": "이네/네",
    "이지": "이지/지", "지": "이지/지",
    "이니까": "이니까/니까", "니까": "이니까/니까",
    "이거든": "이거든/거든", "거든": "이거든/거든",
    "이래": "이래/래", "래": "이래/래",
    "이구나": "이구나/구나", "구나": "이구나/구나",
    "이나": "이나/나", "나": "이나/나",
    "이더라": "이더라/더라", "더라": "이더라/더라", "이던데": "이던데/던데", "던데": "이던데/던데",
    "이라니": "이라니/라니", "라니": "이라니/라니", "이었네": "이었네/였네", "였네": "이었네/였네",
}
# 형태가 바뀌지 않는 조사·어미
FIXED = ["도", "만", "의", "에서", "에게", "에", "한테", "까지", "부터", "보다", "처럼", "마다",
         "밖에", "조차", "마저", "든지", "대로", "같이", "뿐", "하고",
         # 받침과 무관하게 형태가 같은 서술격 조사 활용형
         "인데", "입니다", "이기도", "이자", "이라면",
         # 복수형 '들' (+ 조사): 급식충들, 급식충들이 …
         "들", "들이", "들은", "들을", "들도", "들의", "들과", "들이랑", "들한테", "들에게", "들끼리", "들만", "들이야"]
JOSA = sorted(set(list(ALT_PAIRS) + FIXED), key=len, reverse=True) + [""]

# 1글자 표제어('각','썸','짤')는 아무 조사나 붙이면 표준어 단어와 겹친다.
# ('각'+'도' = 각도) 그래서 격조사·서술격 조사까지만 허용한다.
MONO_OK = set(ALT_PAIRS) | {"인데", "입니다", "이기도", "이자", "이라면", ""}

PUNCT = ".,!?~;:…·'\"()[]<>·♡❤ㅋㅎㅠㅜ"
WORD_RE = re.compile(r"\S+")


# ─────────────────────────────────────────── 한글 처리
def has_batchim(ch):
    c = ord(ch) - 0xAC00
    return 0 <= c < 11172 and c % 28 != 0


def is_rieul(ch):
    c = ord(ch) - 0xAC00
    return 0 <= c < 11172 and c % 28 == 8


def pick_josa(word, pair):
    a, b = pair.split("/")
    ch = word[-1]
    if a.startswith("으로"):
        return a if (has_batchim(ch) and not is_rieul(ch)) else b
    return a if has_batchim(ch) else b


def collapse(s):
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def to_jamo(s):
    out = []
    for ch in s:
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            out.append(CHO[c // 588])
            out.append(JUNG[(c % 588) // 28])
            if JONG[c % 28] != " ":
                out.append(JONG[c % 28])
        elif ch.strip() and ch not in ".-_·":
            out.append(ch)
    return "".join(out)


def norm_key(s):
    """음절 축약 -> 자모 분해.

    자모 단계에서 또 축약하면 서로 다른 말이 같아진다.
    예) 저메추 = ㅈㅓㅁㅔㅊㅜ, 점메추 = ㅈㅓㅁㅁㅔㅊㅜ -> 자모 축약 시 둘 다 ㅈㅓㅁㅔㅊㅜ
    그래서 축약은 음절 단계에서만 한다. (만렙렙렙 -> 만렙)
    """
    return to_jamo(collapse(s))


def edit_distance(a, b, cap):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


# ─────────────────────────────────────────── 변환기
class Converter:
    def __init__(self, lexicon=None, blocklist=None, fuzzy=True,
                 min_fuzzy_jamo=7, data_dir=None, notes=None):
        data_dir = data_dir or os.path.join(HERE, "data")
        if lexicon is None:
            self.lex, self.notes = load_lexicon(os.path.join(data_dir, "lexicon.csv"), with_notes=True)
        else:
            self.lex, self.notes = lexicon, (notes or {})
        if blocklist is None:
            blocklist = load_blocklist(os.path.join(data_dir, "common_words.txt"))
        self.block = blocklist - set(self.lex)
        self.fuzzy = fuzzy
        self.min_fuzzy = min_fuzzy_jamo
        self.exact = {}
        for s in sorted(self.lex, key=len, reverse=True):
            self.exact.setdefault(norm_key(s), s)
        # 첫 자모별로 묶어두면 퍼지 탐색이 빨라진다.
        # 단, 표준어와 자모 1개 차이밖에 안 나는 항목은 퍼지에서 뺀다.
        # (옆그레이드 ↔ 업그레이드 처럼 한 끗 차이면 오탐이 난다)
        block_keys = {}
        for w in self.block:
            block_keys.setdefault(norm_key(w), w)
        self.by_first, self.no_fuzzy = {}, set()
        for k, s in self.exact.items():
            if len(k) < self.min_fuzzy:
                continue
            # 'ㅡ다'로 끝나는 용언 항목은 활용형이 많아 퍼지에서 뺀다.
            # (신박하더라 -> '신박하더'가 '신박하다'로 잘못 붙는 것을 막는다)
            risky = s.endswith(("다", "요", "네", "지")) or any(
                edit_distance(k, bk, 1) <= 1 for bk in block_keys
                if bk and bk[0] == k[0] and abs(len(bk) - len(k)) <= 1)
            if risky:
                self.no_fuzzy.add(s)
                continue
            self.by_first.setdefault(k[0], []).append((k, s))

    # ---- 후보 하나를 사전에 맞춰보기
    def lookup(self, stem, allow_fuzzy=True):
        if not stem:
            return None, None
        k = norm_key(stem)
        if k in self.exact:
            # 변이는 글자를 '더하지'(반복·띄어쓰기·점) 빼지 않는다.
            # 그래서 문장에 쓰인 형태가 사전 표제어보다 짧으면 같은 말일 수 없다.
            # (음절 축약 때문에 '아'가 '아아'로 잡히던 문제를 막는다)
            cand = self.exact[k]
            if len(to_jamo(stem)) >= len(to_jamo(cand)):
                return cand, "exact"
            return None, None
        if not (self.fuzzy and allow_fuzzy) or len(k) < self.min_fuzzy or stem in self.block:
            return None, None
        best, bd = None, 99
        for kk, s in self.by_first.get(k[0], ()):
            if abs(len(kk) - len(k)) > 1:
                continue
            if len(to_jamo(stem)) < len(to_jamo(s)) - 1:
                continue
            d = edit_distance(k, kk, 1)
            if d <= 1 and d < bd:
                bd, best = d, s
        return (best, "fuzzy") if best else (None, None)

    # ---- 어절에서 (어간, 조사) 분리해서 맞춰보기
    def _try_token(self, token, allow_fuzzy=True):
        core = token.rstrip(PUNCT)
        if not core:
            return None
        # 조사를 떼어낸 어떤 형태라도 표준어 빈출 단어면 퍼지 매칭을 끈다.
        # (사건이라 -> '사건' 이 표준어이므로, '사건이' 를 신조어로 추측하지 않는다)
        stems = [core[: len(core) - len(jo)] if jo else core
                 for jo in JOSA if not jo or core.endswith(jo)]
        safe_only = any(st in self.block for st in stems if st) or not allow_fuzzy
        for jo in JOSA:
            if jo and not core.endswith(jo):
                continue
            stem = core[: len(core) - len(jo)] if jo else core
            slang, how = self.lookup(stem, allow_fuzzy=not safe_only)
            if slang:
                std = self.lex[slang]
                if len(slang) == 1 and jo not in MONO_OK:
                    continue
                new_jo = pick_josa(std, ALT_PAIRS[jo]) if jo in ALT_PAIRS else jo
                return dict(slang=slang, standard=std, stem=stem, josa=jo,
                            replacement=std + new_jo + token[len(core):], how=how,
                            note=self.notes.get(slang, ""))
        return None

    def convert(self, text, detail=False):
        """반환: 변환된 문자열 (detail=True 면 (문자열, 바뀐 목록))."""
        spans = [(m.start(), m.end(), m.group()) for m in WORD_RE.finditer(text)]
        out, hits, i, cursor = [], [], 0, 0
        while i < len(spans):
            s, e, w = spans[i]
            hit = None
            # 띄어쓰기가 끼어든 변이: 두 어절을 붙여서 먼저 시도
            if i + 1 < len(spans):
                s2, e2, w2 = spans[i + 1]
                hit = self._try_token(w + w2, allow_fuzzy=False)
                if hit:
                    e = e2
            if not hit:
                hit = self._try_token(w)
            if hit:
                out.append(text[cursor:s])
                out.append(hit["replacement"])
                cursor = e
                hits.append(hit)
                i += 2 if e != spans[i][1] else 1
            else:
                i += 1
        out.append(text[cursor:])
        result = "".join(out)
        return (result, hits) if detail else result

    __call__ = convert


# ─────────────────────────────────────────── 파일 읽기
def load_lexicon(path=None, with_notes=False):
    """note 열이 있으면 경고 문구도 함께 읽는다. (비하 / 주의 / 빈칸)"""
    path = path or os.path.join(HERE, "data", "lexicon.csv")
    lex, notes = {}, {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = r["slang"].strip()
            lex[k] = r["standard"].strip()
            notes[k] = (r.get("note") or "").strip()
    return (lex, notes) if with_notes else lex


def load_blocklist(path=None):
    path = path or os.path.join(HERE, "data", "common_words.txt")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


if __name__ == "__main__":
    conv = Converter()
    tests = ["오운완 인증합니다ㅋㅋ", "점메 추 좀 해줘", "만렙렙렙 찍었다", "오.운완 했어",
             "갓생이랑 워라밸 둘 다 챙기고 싶어", "내일 아침 회의가 한 시간 늦춰졌대요",
             "오운완을 했어", "학식 먹으러 가자"]
    for t in (sys.argv[1:] or tests):
        res, hits = conv.convert(t, detail=True)
        tag = " ".join(f"[{h['slang']}:{h['how']}]" for h in hits) or "(변환 없음)"
        print(f"{t}\n  -> {res}   {tag}")
        for h in hits:
            if h["note"] == "비하":
                print(f"     ※ '{h['slang']}'은(는) 사람을 깎아내리는 표현입니다. 쓰지 않는 편이 좋습니다.")
            elif h["note"] == "주의":
                print(f"     ※ '{h['slang']}'은(는) 상대가 불쾌하게 느낄 수 있는 표현입니다.")
        print()
