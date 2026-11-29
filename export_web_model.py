"""학습한 LSTM 가중치를 웹(브라우저)에서 쓸 수 있게 web/tagger.js 로 내보낸다.

큰 행렬(임베딩, LSTM)은 8비트 정수로 줄인다 (열/행마다 배율 하나).
  float32 1.1MB → 약 0.4MB.  줄인 뒤에도 결과가 같은지 --check 로 확인한다.

    python export_web_model.py --check
"""
import argparse
import base64
import json
import os

import numpy as np

from matcher import ALT_PAIRS, JOSA, PUNCT
from tagger_common import load_context_words
from train_tagger import CKPT, load

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web", "tagger.js")


def q_cols(W):
    s = np.abs(W).max(axis=0) / 127.0 + 1e-12
    q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return q, s


def q_rows(W):
    s = np.abs(W).max(axis=1) / 127.0 + 1e-12
    q = np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def b64(q):
    return base64.b64encode(q.tobytes()).decode("ascii")


def rnd(a, k=6):
    return [round(float(x), k) for x in np.asarray(a).reshape(-1)]


def quantized_copy(m):
    """8비트로 줄였다가 되돌린 가중치를 넣은 모델 (확인용)."""
    import copy
    m2 = copy.deepcopy(m)
    q, s = q_rows(m.embed.params[0]); m2.embed.params[0][...] = q * s[:, None]
    for lstm2, lstm in ((m2.fwd, m.fwd), (m2.bwd, m.bwd)):
        for k in (0, 1):
            q, s = q_cols(lstm.params[k]); lstm2.params[k][...] = q * s
    return m2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    m = load(a.ckpt)
    from train_tagger import load_vocab
    vocab = load_vocab(a.ckpt)

    def lstm_part(l):
        Wx, Wh, b = l.params
        qx, sx = q_cols(Wx); qh, sh = q_cols(Wh)
        return {"Wx": b64(qx), "sx": rnd(sx, 8), "Wh": b64(qh), "sh": rnd(sh, 8), "b": rnd(b)}

    qe, se = q_rows(m.embed.params[0])
    ctx = {w: [list(t) for t in v] for w, v in load_context_words().items()}
    data = {
        "E": m.E, "H": m.H, "V": m.V, "nFeat": m.n_feat, "maxlen": 128,
        "vocab": vocab,
        "emb": b64(qe), "embS": rnd(se, 8),
        "fwd": lstm_part(m.fwd), "bwd": lstm_part(m.bwd),
        "tagW": rnd(m.W_tag), "tagB": rnd(m.b_tag),
        "senseW": rnd(m.W_sense), "senseB": rnd(m.b_sense),
        "noteW": rnd(m.W_note), "noteB": rnd(m.b_note),
        "ctx": ctx, "josa": JOSA, "alt": ALT_PAIRS, "punct": PUNCT,
    }
    js = ("/* 뻐꾸기 LSTM 탐지 모델 가중치 (export_web_model.py 가 만든 파일, 직접 고치지 마세요) */\n"
          "window.CUCKOO_LSTM = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(js)
    print(f"web/tagger.js  {len(js.encode('utf-8')) / 1024:.0f}KB")

    if a.check:
        from train_tagger import batches, encode, load_split, make_scanner
        from lstm_pipeline import LSTMConverter
        conv = LSTMConverter(ckpt=a.ckpt)
        m2 = quantized_copy(m)
        same = total = 0
        for split in ("test_seen", "test_context", "test_identity", "test_unseen"):
            items = load_split(split)
            texts = [it["text"] for it in items]
            for k in range(0, len(texts), 128):
                xs, lens, ft = conv._encode(texts[k:k + 128])
                p1 = m.predict(xs, lens, ft)
                p2 = m2.predict(xs, lens, ft)
                for x, y in zip(p1, p2):
                    total += 1
                    same += [(s, e) for s, e, *_ in x] == [(s, e) for s, e, *_ in y]
        print(f"8비트로 줄인 모델과 원래 모델의 탐지 결과 일치: {same}/{total} ({100 * same / total:.2f}%)")


if __name__ == "__main__":
    main()
