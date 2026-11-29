"""변환기.

    python predict.py --explain --text "라떼는 말이야 다 걸어 다녔어"     # 기본: LSTM 모드
    python predict.py --text "오운완 인증합니다ㅋㅋ"
    python predict.py --mode dict --text "점메 추 좀"
    python predict.py --mode hybrid --explain --text "뉴비라 아직 잘 몰라"

모드
----
  lstm    양방향 LSTM이 신조어를 찾고 문맥·뜻·표현 종류를 판단 → 사전이 바꿈  ← 기본값
          (lstm_pipeline.py, nn/tagger.py)

아래 셋은 이전 단계의 방식이다 (비교용).
  dict    사전 매칭만 (matcher.py). 빠르고 정확하지만 사전에 없으면 못 바꿈
  model   학습한 seq2seq만 (copy_bi). 사전 없이 동작하지만 문장을 다시 써서 불안정
  hybrid  사전을 먼저 쓰고, 사전이 아무것도 못 찾았을 때만 seq2seq 모델에 넘김

왜 이 순서인가
--------------
둘의 약점이 겹치지 않는다.

                     등록된 신조어   철자 변이   미등록 신조어   나머지 글자 보존
    사전 매칭            거의 정확      95%+        못 함          구조적으로 보장
    신경망               중간          낮음        가끔 됨         학습에 의존

사전이 할 수 있는 일은 사전에 맡기고, 사전이 손을 못 대는 문장에서만 모델을 쓴다.
모델은 '마지막 시도'이므로, 모델이 손대는 문장 수 자체가 적다.
"""
import argparse, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from matcher import Converter as DictConverter  # noqa: E402


class Pipeline:
    """사전 + 신경망 변환 파이프라인."""

    def __init__(self, mode="lstm", kind="copy_bi", fuzzy=True):
        self.mode = mode
        if mode == "lstm":
            from lstm_pipeline import LSTMConverter
            self.lstm = LSTMConverter()
            self.dict_conv = self.lstm.dict
            self.model = None
            return
        self.dict_conv = DictConverter(fuzzy=fuzzy) if mode in ("dict", "hybrid") else None
        self.model = None
        if mode in ("model", "hybrid"):
            try:
                from evaluate import load_model
                from nn.evalutil import translate
                self.model, self.vocab, self.reverse, _ = load_model(kind)
                self._translate = translate
            except Exception as e:                     # 체크포인트가 없으면 사전만으로 동작
                if mode == "model":
                    raise
                print(f"[안내] 신경망을 불러오지 못해 사전만 사용합니다 ({e})", file=sys.stderr)

    def _run_model(self, texts):
        return self._translate(self.model, self.vocab, texts, self.reverse)

    def convert(self, text):
        """반환: dict(result, source, hits)"""
        if self.mode == "lstm":
            r = self.lstm.analyze(text)
            hits = [dict(stem=f["surface"], slang=f["slang"], standard=f["standard"], how="lstm",
                         note=f["dict_note"] or ("" if f["note"] == "일반" else f["note"]),
                         model_note=f["note"], confidence=f["confidence"], sense=f["sense"])
                    for f in r["spans"] if f["known"]]
            unknown = [dict(surface=f["surface"], note=f["note"], confidence=f["confidence"])
                       for f in r["spans"] if not f["known"]]
            return dict(result=r["result"], source="lstm" if hits else "none", hits=hits,
                        unknown=unknown, density=r["density"])
        if self.mode == "model":
            return dict(result=self._run_model([text])[0], source="model", hits=[])
        res, hits = self.dict_conv.convert(text, detail=True)
        if hits or self.mode == "dict" or self.model is None:
            return dict(result=res, source="dict" if hits else "none", hits=hits)
        # 사전이 아무것도 못 찾았을 때만 모델에 넘긴다
        out = self._run_model([text])[0]
        if self._acceptable(text, out):
            return dict(result=out, source="model", hits=[])
        return dict(result=text, source="none", hits=[])

    @staticmethod
    def _acceptable(src, out, min_ratio=0.55, max_growth=2.2):
        """모델이 문장을 망가뜨렸으면 차라리 원문을 돌려준다.

        seq2seq는 문장을 한 글자씩 다시 쓰기 때문에 가끔 크게 어긋난다.
        예) '오운와 했어' -> '오운 했래의 어울리는 게임 와운 했어'
        바꾸지 못하는 것보다 엉뚱하게 바꾸는 쪽이 사용자에게 훨씬 나쁘므로,
        원문과 너무 달라지면 변환을 포기한다.
        """
        import difflib
        if not out.strip() or out == src:
            return False
        if len(out) > len(src) * max_growth + 10:
            return False
        return difflib.SequenceMatcher(None, src, out).ratio() >= min_ratio

    def __call__(self, text):
        return self.convert(text)["result"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="lstm", choices=["lstm", "dict", "model", "hybrid"])
    ap.add_argument("--kind", default="copy_bi")
    ap.add_argument("--no_fuzzy", action="store_true", help="철자 변이 매칭을 끈다")
    ap.add_argument("--explain", action="store_true", help="무엇이 어떻게 바뀌었는지 보여준다")
    ap.add_argument("--text", default=None)
    a = ap.parse_args()

    pipe = Pipeline(a.mode, a.kind, fuzzy=not a.no_fuzzy)

    def show(t):
        r = pipe.convert(t)
        print(r["result"])
        if a.explain:
            label = {"lstm": "LSTM", "dict": "사전", "model": "신경망", "none": "변환 없음"}[r["source"]]
            print(f"   [{label}]", end="")
            for h in r["hits"]:
                extra = f" 확신 {h['confidence']:.2f}" if "confidence" in h else ""
                print(f" {h['stem']} → {h['standard']} ({h['how']}{extra})", end="")
            print()
            for u in r.get("unknown", []):
                print(f"   ? '{u['surface']}'은(는) 사전에 없는 신조어 같습니다 (표현: {u['note']})")
            for h in r["hits"]:
                if h.get("note") == "비하":
                    print(f"   ※ '{h['slang']}'은(는) 사람을 깎아내리는 표현입니다. 쓰지 않는 편이 좋습니다.")
                elif h.get("note") == "주의":
                    print(f"   ※ '{h['slang']}'은(는) 상대가 불쾌하게 느낄 수 있는 표현입니다.")

    if a.text:
        show(a.text)
        return
    print("문장을 입력하세요 (빈 줄이면 종료)")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        show(line)


if __name__ == "__main__":
    main()
