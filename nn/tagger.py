"""양방향 LSTM 신조어 탐지 모델 (다중 출력).

    글자 ID ─ 임베딩 ┐
    사전 힌트(2) ────┴─┬─ 앞→뒤 LSTM ─┐
                      └─ 뒤→앞 LSTM ─┴─ [h_f ; h_b]  (글자마다 앞뒤 문맥을 다 본 벡터)
                                            │
            ┌───────────────────────────────┼──────────────────────────────┐
      ① 글자별 태그 O/B/I            ② 구간 평균 → 뜻 선택            ③ 구간 평균 → 일반/주의/비하
      (탐지 + 바꿀지 문맥 판단)        (각·딜·힐처럼 뜻이 둘인 말)       (경고가 필요한 말인가)

역전파는 모두 손으로 유도해 구현했다 (자동 미분 없음).  gradient_check() 로 수치 미분과 비교한다.
"""
import numpy as np

from .layers import TimeEmbedding, TimeLSTM

TAG_O, TAG_B, TAG_I = 0, 1, 2


def _rev_index(lens, T):
    """오른쪽 패딩된 문장을 문장 길이 안에서만 뒤집는 인덱스. 두 번 적용하면 원래대로 돌아온다."""
    t = np.arange(T)[None, :]
    L = lens[:, None]
    return np.where(t < L, L - 1 - t, t)


def _gather(x, idx):
    return np.take_along_axis(x, idx[:, :, None], axis=1)


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class BiLSTMTagger:
    def __init__(self, V, E=64, H=128, n_sense=2, n_note=3, seed=0, dtype=np.float32,
                 tag_weight=(1.0, 2.0, 2.0), note_weight=(1.0, 4.0, 4.0), n_feat=0):
        rng = np.random.default_rng(seed)
        dt = dtype

        Din = E + n_feat

        def lstm():
            return TimeLSTM((rng.standard_normal((Din, 4 * H)) / np.sqrt(Din)).astype(dt),
                            (rng.standard_normal((H, 4 * H)) / np.sqrt(H)).astype(dt),
                            np.zeros(4 * H, dtype=dt))

        self.V, self.E, self.H, self.n_feat = V, E, H, n_feat
        self.embed = TimeEmbedding((rng.standard_normal((V, E)) * 0.1).astype(dt))
        self.fwd, self.bwd = lstm(), lstm()
        D = 2 * H
        self.W_tag = (rng.standard_normal((D, 3)) / np.sqrt(D)).astype(dt)
        self.b_tag = np.zeros(3, dtype=dt)
        self.W_sense = (rng.standard_normal((D, n_sense)) / np.sqrt(D)).astype(dt)
        self.b_sense = np.zeros(n_sense, dtype=dt)
        self.W_note = (rng.standard_normal((D, n_note)) / np.sqrt(D)).astype(dt)
        self.b_note = np.zeros(n_note, dtype=dt)
        self.tag_w = np.array(tag_weight, dtype=dt)
        self.note_w = np.array(note_weight, dtype=dt)
        self.lam_sense, self.lam_note = 1.0, 1.0

        self.params = (self.embed.params + self.fwd.params + self.bwd.params +
                       [self.W_tag, self.b_tag, self.W_sense, self.b_sense, self.W_note, self.b_note])
        self.grads = (self.embed.grads + self.fwd.grads + self.bwd.grads +
                      [np.zeros_like(p) for p in (self.W_tag, self.b_tag, self.W_sense,
                                                  self.b_sense, self.W_note, self.b_note)])

    # ───────────────────────── 공통 몸통
    def _encode(self, xs, lens, feats=None, drop=0.0, rng=None):
        B, T = xs.shape
        emb = self.embed.forward(xs)                       # (B,T,E)
        if self.n_feat:
            emb = np.concatenate([emb, feats.astype(emb.dtype)], axis=2)   # 사전 힌트를 붙인다
        r = _rev_index(lens, T)
        hf = self.fwd.forward(emb)
        hb = _gather(self.bwd.forward(_gather(emb, r)), r)
        hs = np.concatenate([hf, hb], axis=2)              # (B,T,2H)
        mask = None
        if drop > 0:
            mask = (rng.random(hs.shape) >= drop).astype(hs.dtype) / (1 - drop)
            hs = hs * mask
        self._enc_cache = (r, mask, B, T)
        return hs

    def _encode_backward(self, dhs):
        r, mask, B, T = self._enc_cache
        if mask is not None:
            dhs = dhs * mask
        H = self.H
        dhf, dhb = dhs[:, :, :H], dhs[:, :, H:]
        demb_f, _, _ = self.fwd.backward(np.ascontiguousarray(dhf))
        demb_r, _, _ = self.bwd.backward(np.ascontiguousarray(_gather(dhb, r)))
        demb = demb_f + _gather(demb_r, r)
        self.embed.backward(np.ascontiguousarray(demb[:, :, :self.E]))

    @staticmethod
    def _pool_matrix(spans, B, T, dtype):
        """spans: [(b, s, e), ...]  → 구간 평균을 행렬곱 한 번으로 구하기 위한 (S, B*T) 행렬."""
        M = np.zeros((len(spans), B * T), dtype=dtype)
        for k, (b, s, e) in enumerate(spans):
            M[k, b * T + s: b * T + e] = 1.0 / (e - s)
        return M

    # ───────────────────────── 학습
    def loss(self, xs, lens, tags, spans, feats=None, drop=0.0, rng=None):
        """tags: (B,T) 패딩은 -1.  spans: [(b, s, e, note_id, sense_id, has_sense)]"""
        B, T = xs.shape
        hs = self._encode(xs, lens, feats, drop, rng)
        D = hs.shape[2]
        h2 = hs.reshape(B * T, D)

        # ① 글자별 태그 (가중 교차 엔트로피: O보다 B/I를 놓치는 쪽을 더 크게 벌한다)
        score = h2 @ self.W_tag + self.b_tag
        p = _softmax(score)
        t = tags.reshape(-1)
        valid = t >= 0
        ts = np.where(valid, t, 0)
        w = self.tag_w[ts] * valid
        Z = w.sum() + 1e-12
        L_tag = -(w * np.log(p[np.arange(len(ts)), ts] + 1e-12)).sum() / Z
        dscore = p.copy()
        dscore[np.arange(len(ts)), ts] -= 1
        dscore *= (w / Z)[:, None]

        # ②③ 구간 평균 → 뜻 / 표현 분류
        L_sense = L_note = 0.0
        dpool = None
        if spans:
            M = self._pool_matrix([(b, s, e) for b, s, e, *_ in spans], B, T, hs.dtype)
            pooled = M @ h2                                  # (S,D)
            note_t = np.array([sp[3] for sp in spans])
            pn = _softmax(pooled @ self.W_note + self.b_note)
            wn = self.note_w[note_t]
            Zn = wn.sum()
            L_note = -(wn * np.log(pn[np.arange(len(spans)), note_t] + 1e-12)).sum() / Zn
            dn = pn.copy(); dn[np.arange(len(spans)), note_t] -= 1
            dn *= (wn / Zn)[:, None] * self.lam_note
            dpool = dn @ self.W_note.T
            gW_note, gb_note = pooled.T @ dn, dn.sum(0)

            has = np.array([sp[5] for sp in spans], dtype=bool)
            gW_sense = np.zeros_like(self.W_sense); gb_sense = np.zeros_like(self.b_sense)
            if has.any():
                idx = np.where(has)[0]
                st = np.array([spans[k][4] for k in idx])
                ps = _softmax(pooled[idx] @ self.W_sense + self.b_sense)
                L_sense = -np.log(ps[np.arange(len(idx)), st] + 1e-12).mean()
                ds = ps.copy(); ds[np.arange(len(idx)), st] -= 1
                ds *= self.lam_sense / len(idx)
                dpool[idx] += ds @ self.W_sense.T
                gW_sense, gb_sense = pooled[idx].T @ ds, ds.sum(0)
        else:
            gW_note = np.zeros_like(self.W_note); gb_note = np.zeros_like(self.b_note)
            gW_sense = np.zeros_like(self.W_sense); gb_sense = np.zeros_like(self.b_sense)

        dh2 = dscore @ self.W_tag.T
        if dpool is not None:
            dh2 += M.T @ dpool
        g = self.grads
        g[-6][...] = h2.T @ dscore
        g[-5][...] = dscore.sum(0)
        g[-4][...] = gW_sense
        g[-3][...] = gb_sense
        g[-2][...] = gW_note
        g[-1][...] = gb_note
        self._encode_backward(dh2.reshape(B, T, D))
        total = L_tag + self.lam_sense * L_sense + self.lam_note * L_note
        return total, (L_tag, L_sense, L_note)

    # ───────────────────────── 추론
    def predict(self, xs, lens, feats=None, tau=None):
        """반환: 문장마다 [(s, e, 표현 확률(3), 뜻 확률(2), 구간 확신도)]
        tau: 사전 후보 자리에서 '신조어일 확률(B+I)'이 tau 이상이면 그 후보 전체를 신조어로 본다.
             (검증 세트로 정한 기준. 판단 근거는 여전히 모델의 확률이다)"""
        B, T = xs.shape
        hs = self._encode(xs, lens, feats)
        D = hs.shape[2]
        p = _softmax(hs.reshape(B * T, D) @ self.W_tag + self.b_tag).reshape(B, T, 3)
        tag = p.argmax(-1)
        if tau is not None and feats is not None:
            for b in range(B):
                t = 0
                while t < int(lens[b]):
                    if feats[b, t, 0] > 0:                 # 후보 시작
                        e = t + 1
                        while e < int(lens[b]) and feats[b, e, 1] > 0 and feats[b, e, 0] == 0:
                            e += 1
                        if (tag[b, t:e] == TAG_O).all() and p[b, t:e, 1:].sum(-1).mean() >= tau:
                            tag[b, t] = TAG_B
                            tag[b, t + 1:e] = TAG_I
                        t = e
                    else:
                        t += 1
        results, flat = [], []
        for b in range(B):
            spans, s = [], None
            for t in range(int(lens[b])):
                k = tag[b, t]
                if k == TAG_B or (k == TAG_I and s is None):
                    if s is not None:
                        spans.append((s, t))
                    s = t
                elif k == TAG_O and s is not None:
                    spans.append((s, t)); s = None
            if s is not None:
                spans.append((s, int(lens[b])))
            results.append(spans)
            flat += [(b, s_, e_) for s_, e_ in spans]
        out = [[] for _ in range(B)]
        if flat:
            M = self._pool_matrix(flat, B, T, hs.dtype)
            pooled = M @ hs.reshape(B * T, D)
            pn = _softmax(pooled @ self.W_note + self.b_note)
            ps = _softmax(pooled @ self.W_sense + self.b_sense)
            for k, (b, s_, e_) in enumerate(flat):
                conf = float(p[b, s_:e_, 1:].sum(-1).mean())
                out[b].append((s_, e_, pn[k], ps[k], conf))
        return out


def gradient_check(seed=0):
    """작은 모델로 손 역전파와 수치 미분(중앙 차분)을 비교한다."""
    rng = np.random.default_rng(seed)
    m = BiLSTMTagger(V=13, E=5, H=4, seed=seed, dtype=np.float64, n_feat=2)
    B, T = 3, 7
    xs = rng.integers(1, 13, size=(B, T))
    lens = np.array([7, 5, 3])
    for b in range(B):
        xs[b, lens[b]:] = 0
    tags = rng.integers(0, 3, size=(B, T))
    for b in range(B):
        tags[b, lens[b]:] = -1
    spans = [(0, 1, 4, 2, 1, 1), (1, 0, 2, 0, 0, 0), (2, 1, 3, 1, 0, 1)]
    feats = (rng.random((B, T, 2)) < 0.3).astype(np.float64)
    m.loss(xs, lens, tags, spans, feats)
    grads = [g.copy() for g in m.grads]
    names = ["embed", "fwd.Wx", "fwd.Wh", "fwd.b", "bwd.Wx", "bwd.Wh", "bwd.b",
             "W_tag", "b_tag", "W_sense", "b_sense", "W_note", "b_note"]
    worst = 0.0
    report = []
    for name, P, G in zip(names, m.params, grads):
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + 1e-5; lp, _ = m.loss(xs, lens, tags, spans, feats)
            P[i] = old - 1e-5; lm, _ = m.loss(xs, lens, tags, spans, feats)
            P[i] = old
            num[i] = (lp - lm) / 2e-5
        gmax = max(np.abs(num).max(), np.abs(G).max(), 1e-8)
        err = np.abs(num - G).max() / gmax
        worst = max(worst, err)
        report.append((name, err))
    return worst, report
