"""LSTM 탐지기와 사전 변환기가 함께 쓰는 도구.

- 사전/문맥 단어 읽기
- 모델이 찾은 구간을 사전의 표준어로 바꾸고 조사를 맞추기 (replace_spans)
- 학습 데이터 만들 때 쓰는 구간 찾기 (find_gold_spans, exact_scan)
"""
import csv
import difflib
import os

from matcher import (ALT_PAIRS, JOSA, MONO_OK, PUNCT, WORD_RE, Converter,
                     load_lexicon, norm_key, pick_josa, to_jamo)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

NOTE_NAMES = ["일반", "주의", "비하"]
NOTE_ID = {"": 0, "일반": 0, "주의": 1, "비하": 2}
TAG_O, TAG_B, TAG_I = 0, 1, 2
N_SENSE = 2


def load_context_words(path=None):
    """{단어: [(뜻번호, 표준어, note, 꾸밈형, 하다형), ...]}  뜻이 둘인 단어(각, 딜, 힐)는 모델이 고른다."""
    path = path or os.path.join(DATA, "context_words.csv")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["word"], []).append(
                (int(r["sense"]), r["standard"], (r.get("note") or "").strip(),
                 (r.get("modifier") or "").strip(), (r.get("verb") or "").strip()))
    for w in out:
        out[w].sort()
    return out


def token_end(text, e):
    """e 뒤로 이어지는 같은 어절의 끝 위치."""
    j = e
    while j < len(text) and not text[j].isspace():
        j += 1
    return j


def attach_josa(std, rest):
    """rest = 구간 바로 뒤에 붙은 글자들(같은 어절). 조사면 받침에 맞게 고친다."""
    core = rest.rstrip(PUNCT)
    if core in ALT_PAIRS:
        return pick_josa(std, ALT_PAIRS[core]) + rest[len(core):]
    return rest


def load_verbs(path=None):
    """사전의 동사형: {신조어: 동사 어간}  ('손절했어' → '관계를 정리했어', '읽씹당했어' → '메시지를 읽고 무시당했어')"""
    path = path or os.path.join(DATA, "lexicon.csv")
    with open(path, encoding="utf-8") as f:
        return {r["slang"]: (r.get("verb") or "").strip()
                for r in csv.DictReader(f) if (r.get("verb") or "").strip()}


def load_modifiers(path=None):
    """사전의 꾸밈 형태: {신조어: 꾸밈형}  ('장원영 케이크' → '아주 예쁜 케이크')"""
    path = path or os.path.join(DATA, "lexicon.csv")
    with open(path, encoding="utf-8") as f:
        return {r["slang"]: (r.get("modifier") or "").strip()
                for r in csv.DictReader(f) if (r.get("modifier") or "").strip()}


# 뒤에 오는 말이 명사가 아니라 서술어로 보이면 꾸밈 형태를 쓰지 않는다 ('갓생 살자', '인싸 되고 싶어')
PRED_START = ("같", "처럼", "되", "돼", "됐", "될", "살", "하", "해", "했", "할", "지키", "없", "있", "아니", "맞",
              "인정", "최고", "미쳤", "실화", "그 자체", "이야", "이다", "중")


def use_modifier(text, e):
    """신조어 바로 뒤에 조사 없이 띄어 쓰고 명사가 오면 꾸밈 형태를 쓴다.
    '장원영 케이크' → 꾸밈형 / '장원영이다', '장원영 같아', '장원영 그 자체' → 명사형"""
    if e >= len(text) or not text[e].isspace():
        return False
    ns = e
    while ns < len(text) and text[ns].isspace():
        ns += 1
    nxt = text[ns:token_end(text, ns)]
    if not nxt or not ("가" <= nxt[0] <= "힣"):
        return False
    if nxt.startswith(PRED_START) or nxt in ("그", "그자체", "인정", "ㅇㅈ"):
        return False
    return True


VERB_TAIL = ("하", "해", "했", "할", "한", "함", "합")
VERB_SPACED = ("하", "해", "했")
CHI_TO_HA = {"치": "하", "쳐": "해", "쳤": "했", "칠": "할", "친": "한", "침": "함", "칩": "합"}   # '손절치다' = '손절하다'
INTENS = ("개", "핵", "존")   # 신조어 앞에 붙는 강조 접두어 ('개밤티')
PERSON_END = ("쟁이",)   # 사람을 가리키는 표준어는 띄어 쓴 '하다' 앞에서 동사형으로


def replace_spans(text, items):
    """items: [(s, e, 표준어[, 꾸밈형])]  겹치지 않는다고 가정. 뒤에서부터 바꾼다."""
    out = text
    for it in sorted(items, key=lambda x: -x[0]):
        s, e, std = it[0], it[1], it[2]
        mod = it[3] if len(it) > 3 else ""
        verb = it[4] if len(it) > 4 else ""
        if s > 0 and out[s - 1] in INTENS and (s == 1 or out[s - 2].isspace()):
            # '개밤티다' → '정말 못생긴 모습이다' (앞에 붙은 강조 접두어는 '정말'로)
            s -= 1
            std = "정말 " + std
            mod = "정말 " + mod if mod else ""
            verb = "정말 " + verb if verb else ""
        j = token_end(out, e)
        if verb and out[e:e + 1] in CHI_TO_HA:
            out = out[:s] + verb + CHI_TO_HA[out[e]] + out[e + 1:]   # '손절치지 마' → '관계를 정리하지 마'
            continue
        if verb and out[e:j].startswith(VERB_TAIL + ("당",)):   # '읽씹당했어' → '메시지를 읽고 무시당했어
            out = out[:s] + verb + out[e:]      # '궁예하는' → '근거 없이 추측하는', '손민수했지' → '따라했지'
            continue
        if verb and std.endswith(PERSON_END) and j == e and out[e:e + 1] == " " and out[e + 1:].startswith(VERB_SPACED):
            out = out[:s] + verb + out[e:]      # '손민수 하지 마' → '따라 하지 마' ('따라쟁이 하지 마'는 어색)
            continue
        if mod and j == e and use_modifier(out, e):
            out = out[:s] + mod + out[e:]
            continue
        out = out[:s] + std + attach_josa(std, out[e:j]) + out[j:]
    return out


# ───────────────────────────── 학습 데이터용 구간 찾기
def _norm(s):
    return norm_key(s.replace(" ", "").replace(".", ""))


def find_gold_spans(src, tgt, slangs):
    """원문(src)과 정답(tgt)을 비교해 바뀐 자리를 찾고, 그 안에서 신조어 구간을 정확히 집는다.
    반환: [(s, e, 신조어)] 또는 실패한 신조어가 있으면 None."""
    sm = difflib.SequenceMatcher(None, src, tgt, autojunk=False)
    regions = [(i1, i2) for op, i1, i2, _, _ in sm.get_opcodes() if op != "equal"]
    # 가까운 영역끼리 합친다
    merged = []
    for a, b in regions:
        if merged and a - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    bad_edge = set(PUNCT) | {".", " "}

    def word_start(s):
        return s == 0 or src[s - 1].isspace() or src[s - 1] in PUNCT

    spans, used = [], set()
    for sl in slangs:
        key = _norm(sl)
        best = None
        for need_start in (True, False):          # 어절 첫머리에서 시작하는 구간을 먼저 찾는다
            for ri, (a, b) in enumerate(merged):
                if ri in used:
                    continue
                for s in range(max(0, a - 4), min(len(src), a + 2)):
                    if need_start and not word_start(s):
                        continue
                    for e in range(max(s + 1, b - 2), min(len(src), b + 8) + 1):
                        piece = src[s:e]
                        if piece[0] in bad_edge:
                            continue
                        if piece[-1] in bad_edge and not sl.endswith(piece[-1]):
                            continue
                        if _norm(piece) == key and len(to_jamo(piece)) >= len(to_jamo(sl)):
                            if best is None or (e - s) > (best[1] - best[0]):
                                best = (s, e, ri)
                if best:
                    break
            if best:
                break
        if best is None:
            # 원문에 표제어가 그대로 있으면 그 자리를 쓴다
            k = src.find(sl)
            if k < 0:
                return None
            best = (k, k + len(sl), -1)
        used.add(best[2])
        spans.append((best[0], best[1], sl))
    spans.sort()
    for x, y in zip(spans, spans[1:]):
        if x[1] > y[0]:
            return None
    return spans


class CandidateScanner:
    """사전이 주는 힌트: '이 자리에 사전 단어가 있다' (완전일치만, 퍼지 없음).
    모델 입력에 글자마다 [후보 시작, 후보 안쪽] 두 값으로 붙는다.
    바꿀지 말지는 모델이 문맥을 보고 정한다. 그래서 문맥 단어(라떼, 사이다…)도
    두 뜻 모두에서 후보로 켜지고, 1글자 단어도 제한 없이 후보가 된다.
    웹(app.js)에서도 똑같은 규칙으로 계산한다."""

    def __init__(self, words):
        self.keys = {}
        for w in sorted(words, key=len, reverse=True):
            self.keys.setdefault(norm_key(w), w)

    def _stem(self, core):
        for jo in JOSA:
            if jo and not core.endswith(jo):
                continue
            stem = core[: len(core) - len(jo)] if jo else core
            if not stem:
                continue
            w = self.keys.get(norm_key(stem))
            if w and len(to_jamo(stem)) >= len(to_jamo(w)):
                return len(stem)
        return 0

    def scan(self, text):
        toks = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
        out, i = [], 0
        while i < len(toks):
            s, e = toks[i]
            core = text[s:e].rstrip(PUNCT)
            if i + 1 < len(toks):                         # 띄어쓰기가 낀 변이: 두 어절을 붙여서 먼저
                s2, e2 = toks[i + 1]
                core2 = text[s2:e2].rstrip(PUNCT)
                n = self._stem(core + core2)
                if n > len(core):
                    out.append((s, s2 + (n - len(core))))
                    i += 2
                    continue
            n = self._stem(core)
            if n:
                out.append((s, s + n))
            i += 1
        return out

    def features(self, text, maxlen=None):
        import numpy as np
        L = len(text) if maxlen is None else min(len(text), maxlen)
        f = np.zeros((L, 2), dtype=np.float32)
        for s, e in self.scan(text):
            if s < L:
                f[s, 0] = 1.0
                f[s:min(e, L), 1] = 1.0
        return f


def exact_scan(text, conv, skip=()):
    """사전 완전일치만으로 신조어 자리를 찾는다 (퍼지 없음). 학습용 보조 라벨."""
    found = []
    for m in WORD_RE.finditer(text):
        tok = m.group()
        core = tok.rstrip(PUNCT)
        for jo in JOSA:
            if jo and not core.endswith(jo):
                continue
            stem = core[: len(core) - len(jo)] if jo else core
            if not stem:
                continue
            sl, how = conv.lookup(stem, allow_fuzzy=False)
            if sl and sl not in skip and not (len(sl) == 1 and jo not in MONO_OK):
                found.append((m.start(), m.start() + len(stem), sl))
                break
    return found
