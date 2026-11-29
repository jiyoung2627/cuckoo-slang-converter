"""양방향 LSTM 신조어 탐지 모델 학습.

    python train_tagger.py                 # 기본 설정으로 학습
    python train_tagger.py --epochs 2 --limit 2000   # 빠른 확인

결과: results/ckpt/tagger.npz (가중치), data/tagger/vocab.json (글자 사전), results/tagger_log.csv
"""
import argparse
import csv
import json
import os
import time
from collections import Counter

import numpy as np

from nn.optim import Adam, clip_grads
from nn.tagger import TAG_B, TAG_I, BiLSTMTagger
from tagger_common import CandidateScanner, load_context_words
from matcher import load_lexicon

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(HERE, "data", "tagger")
CKPT = os.path.join(HERE, "results", "ckpt", "tagger.npz")
MAXLEN = 128
PAD, UNK = 0, 1


def load_split(name):
    path = os.path.join(TDIR, f"{name}.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_vocab(items, min_freq=2):
    c = Counter(ch for it in items for ch in it["text"])
    chars = sorted(ch for ch, n in c.items() if n >= min_freq)
    return {ch: i + 2 for i, ch in enumerate(chars)}


def make_scanner(exclude=()):
    """사전 힌트용 단어 목록 = 신조어 사전 + 문맥 단어 (학습에서 뺀 단어는 제외)."""
    words = [w for w in load_lexicon() if w not in exclude] + list(load_context_words())
    return CandidateScanner(words)


def holdout_words():
    h = json.load(open(os.path.join(TDIR, "holdout.json"), encoding="utf-8"))
    return set(h["hold_note"]) | set(h["hold_general"]) | set(h["orig_unseen"])


def encode(items, vocab, scanner):
    out = []
    for it in items:
        text = it["text"][:MAXLEN]
        cands = [(s, min(e, len(text))) for s, e in scanner.scan(it["text"]) if s < len(text)]
        x = np.array([vocab.get(ch, UNK) for ch in text], dtype=np.int64)
        tags = np.zeros(len(text), dtype=np.int64)
        spans = []
        for s, e, _sl, note, sense, *_ in it["spans"]:
            if e > len(text):
                continue
            tags[s] = TAG_B
            tags[s + 1:e] = TAG_I
            has = 1 if it.get("origin") == "context" and it["meta"].get("word") in ("각", "딜", "힐") else 0
            spans.append((s, e, note, sense, has))
        out.append((x, tags, spans, cands))
    return out


def batches(data, bs, rng=None, feat_drop=0.0, char_drop=0.0):
    """feat_drop: 사전 힌트를 후보마다 이 확률로 지운다 (힌트 없이도 찾는 힘을 기르려고)
    char_drop: 글자를 이 확률로 '모르는 글자'로 바꾼다 (문장 틀을 외우지 않게)"""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(chunks)
    for idx in chunks:
        T = max(len(data[i][0]) for i in idx)
        xs = np.zeros((len(idx), T), dtype=np.int64)
        tg = np.full((len(idx), T), -1, dtype=np.int64)
        ft = np.zeros((len(idx), T, 2), dtype=np.float32)
        lens = np.zeros(len(idx), dtype=np.int64)
        spans = []
        for b, i in enumerate(idx):
            x, t, sp, cands = data[i]
            xs[b, :len(x)] = x
            tg[b, :len(x)] = t
            lens[b] = len(x)
            for s, e in cands:
                if rng is not None and feat_drop and rng.random() < feat_drop:
                    continue
                ft[b, s, 0] = 1.0
                ft[b, s:e, 1] = 1.0
            spans += [(b, s, e, n, se, h) for s, e, n, se, h in sp]
        if rng is not None and char_drop:
            hole = (rng.random(xs.shape) < char_drop) & (xs > 0)
            xs = np.where(hole, UNK, xs)
        yield idx, xs, lens, tg, spans, ft


def span_set(item):
    return {(s, e) for s, e, *_ in item["spans"] if e <= MAXLEN}


def evaluate_spans(model, items, data, bs=128):
    tp = fp = fn = 0
    preds = [None] * len(items)
    for idx, xs, lens, _, _, ft in batches(data, bs):
        out = model.predict(xs, lens, ft)
        for b, i in enumerate(idx):
            preds[i] = out[b]
    for it, pr in zip(items, preds):
        g = span_set(it)
        p = {(s, e) for s, e, *_ in pr}
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    F = 2 * P * R / max(P + R, 1e-9)
    return P, R, F, preds


def save(model, path, vocab):
    """가중치와 글자 사전을 한 파일에 같이 저장한다 (둘이 어긋나지 않게)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, *model.params, V=len(vocab) + 2, E=model.E, H=model.H, n_feat=model.n_feat,
             vocab=json.dumps(vocab, ensure_ascii=False))


def load_vocab(path):
    z = np.load(path)
    if "vocab" in z:
        return json.loads(str(z["vocab"]))
    return json.load(open(os.path.join(TDIR, "vocab.json"), encoding="utf-8"))


def load(path):
    z = np.load(path)
    m = BiLSTMTagger(int(z["V"]), int(z["E"]), int(z["H"]), n_feat=int(z["n_feat"]) if "n_feat" in z else 0)
    for k, p in enumerate(m.params):
        p[...] = z[f"arr_{k}"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--E", type=int, default=64)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--feat_drop", type=float, default=0.25)
    ap.add_argument("--char_drop", type=float, default=0.08)
    ap.add_argument("--no_hint", action="store_true", help="사전 힌트 없이 글자만으로 (비교 실험)")
    ap.add_argument("--full", action="store_true", help="시험용으로 뗀 단어까지 사전 힌트에 포함 (웹용 최종 모델)")
    ap.add_argument("--init_w2v", default="", help="Skip-gram으로 미리 학습한 글자 벡터(npz)로 임베딩 초기화")
    ap.add_argument("--out", default=CKPT)
    a = ap.parse_args()

    train = load_split("train")
    dev = load_split("dev")
    if a.limit:
        train = train[:a.limit]
    vocab = build_vocab(train)
    json.dump(vocab, open(os.path.join(TDIR, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
    V = len(vocab) + 2
    scanner = make_scanner(exclude=() if a.full else holdout_words())
    if a.no_hint:
        scanner = CandidateScanner([])
    tr, dv = encode(train, vocab, scanner), encode(dev, vocab, scanner)
    print(f"학습 {len(tr)}문장 · 검증 {len(dv)}문장 · 글자 {V}개", flush=True)

    model = BiLSTMTagger(V, a.E, a.H, seed=a.seed, n_feat=0 if a.no_hint else 2)
    if a.init_w2v:
        z = np.load(a.init_w2v, allow_pickle=True)
        wv, wvocab = z["W"], json.loads(str(z["vocab"]))
        hit = 0
        for ch, i in vocab.items():
            if ch in wvocab:
                model.embed.params[0][i] = wv[wvocab[ch]] * 0.1 / (np.std(wv) + 1e-8)
                hit += 1
        print(f"Word2Vec 벡터로 임베딩 {hit}/{len(vocab)}개 초기화", flush=True)
    opt = Adam(model.params, lr=a.lr)
    rng = np.random.default_rng(a.seed)
    best, log = -1, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        lr = a.lr * (0.85 ** max(0, ep - 4))
        tot = n = 0
        for _, xs, lens, tg, spans, ft in batches(tr, a.bs, rng, a.feat_drop, a.char_drop):
            loss, _ = model.loss(xs, lens, tg, spans, ft if model.n_feat else None, drop=a.drop, rng=rng)
            clip_grads(model.grads, 5.0)
            opt.update(model.params, model.grads, lr=lr)
            tot += loss; n += 1
        P, R, F, _ = evaluate_spans(model, dev, dv)
        dt = time.time() - t0
        mark = ""
        if F > best:
            best = F
            save(model, a.out, vocab)
            mark = "  ← 저장"
        print(f"epoch {ep:2d}  loss {tot / n:.4f}  검증 P {P:.3f} R {R:.3f} F1 {F:.3f}  ({dt:.0f}s){mark}", flush=True)
        log.append(dict(epoch=ep, loss=round(tot / n, 5), P=round(P, 4), R=round(R, 4), F1=round(F, 4), sec=round(dt)))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "tagger_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader(); w.writerows(log)
    print("최고 검증 F1", round(best, 4))


if __name__ == "__main__":
    main()
