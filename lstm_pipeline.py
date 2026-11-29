"""LSTM이 찾고 판단하면, 사전이 바꾼다.

    입력 문장
      │
      ▼  양방향 LSTM (nn/tagger.py)
      ①  어디가 신조어인가 (글자별 O/B/I)       ← 같은 단어라도 문맥상 원래 뜻이면 표시하지 않는다
      ②  뜻이 둘인 말이면 어느 뜻인가          (각, 딜, 힐)
      ③  일반 / 주의 / 비하 중 무엇인가
      │   넘기는 것: [(위치, 고른 뜻, 표현 종류)]
      ▼  사전 (matcher.py, data/context_words.csv)
      ④  찾은 자리를 표준어로 바꾸고 조사를 받침에 맞춘다
      ⑤  사전에 없는 말이면 바꾸지 않고 "사전에 없는 신조어 같아요"로 알린다

    python lstm_pipeline.py "오운완 인증하고 라떼 한 잔 마셨어"
"""
import json
import os
import sys

import numpy as np

from matcher import JOSA, PUNCT, Converter, edit_distance, norm_key, to_jamo
from tagger_common import (VERB_TAIL, NOTE_NAMES, CandidateScanner, load_context_words, load_modifiers, load_verbs, INTENS,
                           replace_spans)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "results", "ckpt", "tagger.npz")
VOCAB = os.path.join(HERE, "data", "tagger", "vocab.json")
MAXLEN = 128


class LSTMConverter:
    def __init__(self, ckpt=CKPT, vocab=VOCAB, lexicon=None, notes=None):
        from train_tagger import load, load_vocab
        self.model = load(ckpt)
        self.vocab = load_vocab(ckpt)
        self.dict = Converter(lexicon=lexicon, notes=notes, fuzzy=True) if lexicon is not None \
            else Converter(fuzzy=True)
        self.ctx = load_context_words()
        self.mods = load_modifiers()
        self.verbs = load_verbs()
        self.ctx_key = {norm_key(w): w for w in self.ctx}
        # 사전 힌트: 모델이 학습 때 받은 것과 똑같이 계산한다
        self.scanner = CandidateScanner(list(self.dict.lex) + list(self.ctx))
        # 철자가 한 끗 다른 말 찾기 (웹 app.js 와 같은 규칙)
        self.exact, self.by_first = {}, {}
        for w in sorted(self.dict.lex, key=len, reverse=True):
            self.exact.setdefault(norm_key(w), w)
        for k, w in self.exact.items():
            if len(k) >= 7:
                self.by_first.setdefault(k[0], []).append((k, w))

    def lookup(self, stem):
        """모델이 신조어라고 정한 자리이므로 오타 1개까지 허용해서 사전과 맞춘다."""
        k = norm_key(stem)
        if not k:
            return None
        w = self.exact.get(k)
        if w:
            return w if len(to_jamo(stem)) >= len(to_jamo(w)) else None
        if len(k) < 7:
            return None
        best, bd = None, 2
        for kk, ww in self.by_first.get(k[0], ()):
            if abs(len(kk) - len(k)) <= 1:
                d = edit_distance(k, kk, 1)
                if d < bd:
                    best, bd = ww, d
        return best

    # 사전에서 표준어 찾기 (모델이 이미 신조어라고 판단했으므로 철자가 조금 달라도 찾는다)
    def _resolve(self, surface, sense_p):
        k = norm_key(surface.replace(" ", ""))
        if k in self.ctx_key:
            w = self.ctx_key[k]
            senses = self.ctx[w]
            pick = 0 if len(senses) == 1 else int(np.argmax(sense_p[:len(senses)]))
            _, std, note, mod, verb = senses[pick]
            self._mod, self._verb = mod, verb
            return w, std, note, (pick if len(senses) > 1 else None)
        sl = self.lookup(surface)
        if sl:
            self._mod, self._verb = self.mods.get(sl, ""), self.verbs.get(sl, "")
            return sl, self.dict.lex[sl], self.dict.notes.get(sl, ""), None
        return None, None, None, None

    def _encode(self, texts):
        T = max(1, max(len(t[:MAXLEN]) for t in texts))
        xs = np.zeros((len(texts), T), dtype=np.int64)
        ft = np.zeros((len(texts), T, 2), dtype=np.float32)
        lens = np.zeros(len(texts), dtype=np.int64)
        for b, t in enumerate(texts):
            f = self.scanner.features(t, MAXLEN)
            t = t[:MAXLEN]
            xs[b, :len(t)] = [self.vocab.get(ch, 1) for ch in t]
            ft[b, :len(t)] = f
            lens[b] = max(1, len(t))
        return xs, lens, ft

    def _candidates(self, text, s, e):
        """모델이 찾은 구간 (s, e) 주변에서 사전과 맞춰 볼 후보 경계들.
        모델은 '이 어절에 바꿀 신조어가 있다'를 정하고, 정확한 끝자리는 사전이 맞춘다.
        (해장장장 → 모델이 '해장'까지만 표시해도 사전이 '해장장장'으로 넓힌다)"""
        ts = s
        while ts > 0 and not text[ts - 1].isspace():
            ts -= 1
        te = e
        while te < len(text) and not text[te].isspace():
            te += 1
        core_e = te
        while core_e > ts and text[core_e - 1] in PUNCT:
            core_e -= 1
        out = []
        # ① 어절에서 조사를 뗀 어간
        for jo in JOSA:
            if jo and not text[ts:core_e].endswith(jo):
                continue
            ce = core_e - len(jo)
            if ce > ts and ce > s:
                out.append((ts, ce))
        # ② 띄어쓰기가 끼어든 변이: 다음 어절까지 붙여서
        if te < len(text) and e >= core_e - 1:
            ns = te
            while ns < len(text) and text[ns].isspace():
                ns += 1
            ne = ns
            while ne < len(text) and not text[ne].isspace():
                ne += 1
            nce = ne
            while nce > ns and text[nce - 1] in PUNCT:
                nce -= 1
            for jo in JOSA:
                if jo and not text[ns:nce].endswith(jo):
                    continue
                if nce - len(jo) > ns:
                    out.append((ts, nce - len(jo)))
        # ③ 모델이 표시한 구간 그대로
        out.append((s, e))
        # ④ 앞에 강조 접두어가 붙은 경우: '개밤티다' → '밤티'
        out += [(a + 1, b) for a, b in out if text[a] in INTENS and b - a >= 3 and (a == 0 or text[a - 1].isspace())]
        return out

    @staticmethod
    def _ok_tail(text, e):
        """단어 바로 뒤(같은 어절)가 비었거나 조사·어미이거나 '하-/해-/했-…'으로 시작하면 OK."""
        j = e
        while j < len(text) and not text[j].isspace():
            j += 1
        rest = text[e:j].rstrip(PUNCT)
        return rest == "" or rest in JOSA or rest.startswith(VERB_TAIL)

    @staticmethod
    def _word_stem(text, s, e):
        """(s, e)가 든 어절에서 조사와 문장부호를 뗀 부분. '킹받프로맥'까지만 표시돼도 '킹받프로맥스'로."""
        ts = s
        while ts > 0 and not text[ts - 1].isspace():
            ts -= 1
        te = e
        while te < len(text) and not text[te].isspace():
            te += 1
        ce = te
        while ce > ts and text[ce - 1] in PUNCT:
            ce -= 1
        for jo in JOSA:
            if jo and text[ts:ce].endswith(jo) and ce - len(jo) - ts >= 2 and ce - len(jo) > s:
                return ts, ce - len(jo)
        return ts, max(ce, e)

    def analyze(self, texts):
        if isinstance(texts, str):
            return self.analyze([texts])[0]
        xs, lens, ft = self._encode(texts)
        preds = self.model.predict(xs, lens, ft if self.model.n_feat else None)
        results = []
        for text, pr in zip(texts, preds):
            found, repl = [], []
            taken = []
            for s, e, note_p, sense_p, conf in pr:
                slang = std = dict_note = sense = None
                bad_form = False
                for cs, ce in self._candidates(text, s, e):
                    if any(cs < b and ce > a for a, b in taken):
                        continue
                    slang, std, dict_note, sense = self._resolve(text[cs:ce], sense_p)
                    if slang and slang in self.ctx and not self._ok_tail(text, ce):
                        # 문맥 단어 뒤에 조사가 아닌 게 붙으면 다른 단어다 (직관+적으로 = 직관적으로)
                        slang = None
                        bad_form = True
                        continue
                    if slang:
                        s, e = cs, ce
                        break
                if slang is None and bad_form:
                    continue
                if any(s < b and e > a for a, b in taken):
                    continue
                taken.append((s, e))
                surface = text[s:e]
                if slang is None and (conf < 0.8 or len(surface.strip()) < 2):
                    continue      # 사전에 없고 확신도 낮은 표시는 알리지 않는다
                if slang is None:
                    s, e = self._word_stem(text, s, e)   # 사전에 없는 말은 어절의 조사 앞까지 보여 준다
                    surface = text[s:e]
                item = dict(start=s, end=e, surface=surface, slang=slang, standard=std,
                            known=slang is not None, confidence=round(conf, 3),
                            note=NOTE_NAMES[int(np.argmax(note_p))],
                            note_prob=[round(float(x), 3) for x in note_p],
                            dict_note=dict_note or "", sense=sense)
                found.append(item)
                if slang is not None:
                    repl.append((s, e, std, self._mod, self._verb))
            letters = sum(1 for ch in text if not ch.isspace()) or 1
            density = sum(f["end"] - f["start"] for f in found) / letters
            results.append(dict(text=text, result=replace_spans(text, repl), spans=found,
                                density=round(density, 3)))
        return results

    def convert(self, text):
        return self.analyze(text)["result"]

    __call__ = convert


if __name__ == "__main__":
    conv = LSTMConverter()
    tests = sys.argv[1:] or [
        "오운완 인증하고 라떼 한 잔 마셨어",
        "라떼는 말이야 다 걸어 다녔어",
        "편의점에서 사이다 사 왔어",
        "그 대답 완전 사이다였어",
        "오늘 힐 신고 나왔더니 발 아파",
        "힐 좀 줘 피 없어",
        "댓글에 급식충이라고 적혀 있었어",
        "점메 추 좀 해줘",
        "내일 아침 회의가 한 시간 늦춰졌대요",
    ]
    for r in conv.analyze(tests):
        print(r["text"], "\n  ->", r["result"])
        for f in r["spans"]:
            tag = f"{f['surface']}→{f['standard']}" if f["known"] else f"{f['surface']} (사전에 없는 신조어 같음)"
            print(f"     [{tag}] 표현:{f['note']} 확신:{f['confidence']}" +
                  (f" 뜻:{f['sense']}" if f["sense"] is not None else ""))
