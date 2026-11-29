"""Word2Vec (Skip-gram + 네거티브 샘플링)을 numpy로 직접 구현해 글자 벡터를 미리 학습한다.

발표 자료의 참조 코드(Gensim Word2Vec, sg=1)와 같은 방식이다:
  가운데 글자로 주변 글자를 맞히도록 학습 → 비슷한 자리에 쓰이는 글자는 비슷한 벡터를 갖는다.

학습한 벡터는 LSTM 탐지기의 임베딩 초기값으로 쓴다 (train_tagger.py --init_w2v).
    python word2vec_skipgram.py
결과: results/ckpt/w2v_char.npz
"""
import json
import os
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ckpt", "w2v_char.npz")


def corpus():
    texts = []
    with open(os.path.join(HERE, "data", "tagger", "train.jsonl"), encoding="utf-8") as f:
        texts += [json.loads(l)["text"] for l in f]
    with open(os.path.join(HERE, "data", "carriers.txt"), encoding="utf-8") as f:
        texts += [l.strip() for l in f if l.strip()]
    return [t.replace(" ", "") for t in texts]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def main(D=64, window=3, neg=5, epochs=4, lr0=0.025, bs=2048, seed=0):
    rng = np.random.default_rng(seed)
    texts = corpus()
    cnt = Counter(ch for t in texts for ch in t)
    chars = [ch for ch, n in cnt.items() if n >= 2]
    vocab = {ch: i for i, ch in enumerate(chars)}
    V = len(vocab)
    freq = np.array([cnt[ch] for ch in chars], dtype=np.float64)
    noise = freq ** 0.75; noise /= noise.sum()

    # 가운데-주변 글자 쌍 만들기 (창 크기는 매번 1~window 중 무작위: 가까운 글자에 더 큰 비중)
    centers, contexts = [], []
    for t in texts:
        ids = [vocab[ch] for ch in t if ch in vocab]
        for i, c in enumerate(ids):
            w = rng.integers(1, window + 1)
            for j in range(max(0, i - w), min(len(ids), i + w + 1)):
                if j != i:
                    centers.append(c); contexts.append(ids[j])
    centers = np.array(centers); contexts = np.array(contexts)
    N = len(centers)
    print(f"글자 {V}개 · 학습 쌍 {N:,}개", flush=True)

    W_in = ((rng.random((V, D)) - 0.5) / D).astype(np.float32)
    W_out = np.zeros((V, D), dtype=np.float32)
    total_steps = epochs * ((N + bs - 1) // bs)
    step = 0
    for ep in range(epochs):
        t0 = time.time()
        perm = rng.permutation(N)
        loss_sum = 0.0
        for k in range(0, N, bs):
            idx = perm[k:k + bs]
            c, o = centers[idx], contexts[idx]
            ng = rng.choice(V, size=(len(idx), neg), p=noise)
            lr = lr0 * max(1e-4, 1 - step / total_steps)
            u = W_in[c]                                   # (B,D)
            vo = W_out[o]                                 # (B,D)
            vn = W_out[ng]                                # (B,K,D)
            sp = sigmoid((u * vo).sum(1))                 # 정답 쌍 점수
            sn = sigmoid(np.einsum("bd,bkd->bk", u, vn))  # 가짜 쌍 점수
            loss_sum += float(-np.log(sp + 1e-9).mean() - np.log(1 - sn + 1e-9).sum(1).mean())
            # 손으로 유도한 기울기
            gp = (sp - 1)[:, None]                        # dL/d(u·vo)
            gn = sn[:, :, None]                           # dL/d(u·vn)
            du = gp * vo + (gn * vn).sum(1)
            dvo = gp * u
            dvn = gn * u[:, None, :]
            np.add.at(W_in, c, -lr * du)
            np.add.at(W_out, o, -lr * dvo)
            np.add.at(W_out, ng.reshape(-1), -lr * dvn.reshape(-1, D))
            step += 1
        print(f"epoch {ep + 1}  loss {loss_sum / ((N + bs - 1) // bs):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, W=W_in, vocab=json.dumps(vocab, ensure_ascii=False))
    # 확인: 비슷한 글자
    Wn = W_in / (np.linalg.norm(W_in, axis=1, keepdims=True) + 1e-8)
    for q in ["충", "녀", "잼", "꿀", "ㅋ", "갓"]:
        if q in vocab:
            sims = Wn @ Wn[vocab[q]]
            top = [chars[i] for i in np.argsort(-sims)[1:8]]
            print(f"  '{q}'와 비슷한 글자: {' '.join(top)}")


if __name__ == "__main__":
    main()
