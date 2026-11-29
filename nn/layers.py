"""수업(밑바닥부터 시작하는 딥러닝 2, Ch05~Ch08) 방식의 numpy 계층 구현.

모든 계층은 params / grads 리스트를 가지며, forward/backward를 직접 구현한다.
(자동 미분 없음 - 역전파를 손으로 유도해서 구현한 부분이 이 프로젝트의 핵심이다)

Ch05/06  TimeEmbedding, TimeLSTM, TimeAffine, TimeSoftmaxWithLoss
Ch08     TimeAttention  (= AttentionWeight[내적 + softmax] + WeightSum[가중합])
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class TimeEmbedding:
    """문자 ID -> 벡터 (시간 방향으로 한꺼번에)."""

    def __init__(self, W):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.idx = None

    def forward(self, xs):
        self.idx = xs
        return self.params[0][xs]

    def backward(self, dout):
        dW = self.grads[0]
        dW[...] = 0
        np.add.at(dW, self.idx, dout)      # 같은 문자가 여러 번 나오면 기울기를 더한다


class TimeLSTM:
    """Ch06 LSTM. 게이트 순서 [f, g, i, o].  stateful=False (미니배치마다 상태 초기화).

    forward(xs, h0, c0) -> hs      (B,T,H)
    backward(dhs, dh_last, dc_last) -> dxs, dh0, dc0
    """

    def __init__(self, Wx, Wh, b):
        self.params = [Wx, Wh, b]
        self.grads = [np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)]
        self.cache = None

    def forward(self, xs, h0=None, c0=None):
        Wx, Wh, b = self.params
        B, T, D = xs.shape
        H = Wh.shape[0]
        h = np.zeros((B, H), dtype=xs.dtype) if h0 is None else h0
        c = np.zeros((B, H), dtype=xs.dtype) if c0 is None else c0
        xW = (xs.reshape(B * T, D) @ Wx + b).reshape(B, T, 4 * H)   # 입력 쪽 계산은 한 번에
        hs = np.empty((B, T, H), dtype=xs.dtype)
        cache = []
        for t in range(T):
            a = xW[:, t] + h @ Wh
            f = sigmoid(a[:, :H]); g = np.tanh(a[:, H:2 * H])
            i = sigmoid(a[:, 2 * H:3 * H]); o = sigmoid(a[:, 3 * H:])
            c_new = f * c + g * i
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((f, g, i, o, c, tc, h))
            h, c = h_new, c_new
            hs[:, t] = h
        self.cache = (xs, cache)
        return hs

    def step(self, x, h, c):
        """생성(추론) 시 한 시각만 계산."""
        Wx, Wh, b = self.params
        H = Wh.shape[0]
        a = x @ Wx + h @ Wh + b
        f = sigmoid(a[:, :H]); g = np.tanh(a[:, H:2 * H])
        i = sigmoid(a[:, 2 * H:3 * H]); o = sigmoid(a[:, 3 * H:])
        c = f * c + g * i
        return o * np.tanh(c), c

    def backward(self, dhs, dh_last=None, dc_last=None):
        Wx, Wh, b = self.params
        xs, cache = self.cache
        B, T, D = xs.shape
        H = Wh.shape[0]
        dh_next = np.zeros((B, H), dtype=dhs.dtype) if dh_last is None else dh_last
        dc_next = np.zeros((B, H), dtype=dhs.dtype) if dc_last is None else dc_last
        dxW = np.empty((B, T, 4 * H), dtype=dhs.dtype)
        dWh = np.zeros_like(Wh)
        for t in reversed(range(T)):
            f, g, i, o, c_prev, tc, h_prev = cache[t]
            dh = dhs[:, t] + dh_next
            do = dh * tc
            dc = dc_next + dh * o * (1 - tc ** 2)
            df = dc * c_prev
            dg = dc * i
            di = dc * g
            dc_next = dc * f
            da = np.concatenate([df * f * (1 - f), dg * (1 - g ** 2),
                                 di * i * (1 - i), do * o * (1 - o)], axis=1)
            dxW[:, t] = da
            dWh += h_prev.T @ da
            dh_next = da @ Wh.T
        dxW2 = dxW.reshape(B * T, 4 * H)
        self.grads[0][...] = xs.reshape(B * T, D).T @ dxW2
        self.grads[1][...] = dWh
        self.grads[2][...] = dxW2.sum(axis=0)
        dxs = (dxW2 @ Wx.T).reshape(B, T, D)
        return dxs, dh_next, dc_next


class TimeAffine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x):
        W, b = self.params
        B, T, D = x.shape
        self.x = x
        return (x.reshape(B * T, D) @ W + b).reshape(B, T, -1)

    def backward(self, dout):
        W, b = self.params
        B, T, V = dout.shape
        d2 = dout.reshape(B * T, V)
        self.grads[0][...] = self.x.reshape(B * T, -1).T @ d2
        self.grads[1][...] = d2.sum(axis=0)
        return (d2 @ W.T).reshape(self.x.shape)


class TimeSoftmaxWithLoss:
    """Softmax + 교차 엔트로피. 정답이 ignore_label(-1)인 위치(패딩)는 손실에서 제외."""

    def __init__(self, ignore_label=-1):
        self.ignore = ignore_label
        self.cache = None

    def forward(self, xs, ts):
        B, T, V = xs.shape
        x = xs.reshape(B * T, V)
        t = ts.reshape(B * T)
        valid = t != self.ignore
        x = x - x.max(axis=1, keepdims=True)
        y = np.exp(x)
        y /= y.sum(axis=1, keepdims=True)
        t_safe = np.where(valid, t, 0)
        ll = np.log(y[np.arange(B * T), t_safe] + 1e-12)
        n = max(int(valid.sum()), 1)
        self.cache = (y, t_safe, valid, n, (B, T, V))
        return -(ll * valid).sum() / n

    def backward(self, dout=1.0):
        y, t_safe, valid, n, shape = self.cache
        dx = y.copy()
        dx[np.arange(len(t_safe)), t_safe] -= 1
        dx *= valid[:, None]
        dx /= n
        return (dx * dout).reshape(shape)


class TimeAttention:
    """Ch08 어텐션 (내적 방식).  Decoder의 모든 시각을 한 번에 처리한다.

        AttentionWeight :  score[b,t,s] = <dec_h[b,t], enc_hs[b,s]>  ->  softmax  ->  a
        WeightSum       :  c[b,t]       = sum_s a[b,t,s] * enc_hs[b,s]

    책과 다른 점 하나: 인코더의 패딩 위치는 softmax에서 제외(mask)한다.
    """

    def __init__(self):
        self.params, self.grads = [], []
        self.cache = None
        self.attention_weight = None

    def forward(self, enc_hs, dec_hs, mask):
        scores = np.einsum('bth,bsh->bts', dec_hs, enc_hs)
        scores = np.where(mask[:, None, :], scores, -1e9).astype(enc_hs.dtype)
        scores = scores - scores.max(axis=2, keepdims=True)
        a = np.exp(scores)
        a /= a.sum(axis=2, keepdims=True)
        c = np.einsum('bts,bsh->bth', a, enc_hs)
        self.cache = (enc_hs, dec_hs, a)
        self.attention_weight = a
        return c

    def backward(self, dc, da_extra=None):
        """da_extra: 복사(pointer) 메커니즘이 어텐션 가중치 a에 직접 주는 기울기."""
        enc_hs, dec_hs, a = self.cache
        da = np.einsum('bth,bsh->bts', dc, enc_hs)             # WeightSum 역전파
        if da_extra is not None:
            da = da + da_extra
        denc = np.einsum('bts,bth->bsh', a, dc)
        ds = a * (da - (da * a).sum(axis=2, keepdims=True))   # softmax 역전파
        ddec = np.einsum('bts,bsh->bth', ds, enc_hs)           # 내적 역전파
        denc = denc + np.einsum('bts,bth->bsh', ds, dec_hs)
        return denc, ddec


class CopyMixLoss:
    """복사(pointer) 메커니즘의 혼합 분포 + 교차 엔트로피.  [우리가 추가한 계층]

    Ch08 어텐션은 '맥락 벡터'를 만드는 데만 가중치 a를 쓴다.
    여기서는 a를 '입력 글자를 그대로 가져올 확률'로도 쓴다.

        p_vocab = softmax(score)                      어휘에서 새로 생성
        p_copy[v] = sum_{i : xs[i]=v} a[i]            입력에서 그대로 복사
        g         = sigmoid(z)                        둘 중 어느 쪽을 쓸지 (게이트)
        P = g * p_vocab + (1-g) * p_copy
        L = -mean( log P[정답] )

    역전파(손으로 유도):
        u        = -1 / (P[y] * n)                    유효 위치만
        dp_vocab = u * g          (정답 위치에만)
        dp_copy  = u * (1-g)      (정답 위치에만)
        da[i]   += dp_copy  (단, xs[i] == y 인 i 에만)
        dg       = u * (p_vocab[y] - p_copy[y]),   dz = dg * g(1-g)
    """

    def __init__(self, ignore_label=-1):
        self.ignore = ignore_label
        self.cache = None

    def forward(self, score, g, a, xs_enc, ts_out):
        B, T, V = score.shape
        s = score - score.max(axis=2, keepdims=True)
        pv = np.exp(s)
        pv /= pv.sum(axis=2, keepdims=True)
        # p_copy: 입력 위치의 확률을 해당 글자 ID로 모은다 (scatter-add)
        pc = np.zeros_like(pv)
        bidx = np.arange(B)[:, None, None]
        tidx = np.arange(T)[None, :, None]
        np.add.at(pc, (bidx, tidx, xs_enc[:, None, :]), a)
        P = g * pv + (1.0 - g) * pc
        valid = ts_out != self.ignore
        y = np.where(valid, ts_out, 0)
        Py = P[np.arange(B)[:, None], np.arange(T)[None, :], y]
        n = max(int(valid.sum()), 1)
        loss = -float((np.log(Py + 1e-12) * valid).sum()) / n
        self.cache = (pv, pc, g, a, xs_enc, y, valid, Py, n)
        return loss

    def backward(self):
        pv, pc, g, a, xs_enc, y, valid, Py, n = self.cache
        B, T, V = pv.shape
        u = np.where(valid, -1.0 / (Py + 1e-12) / n, 0.0)          # (B,T)
        bi = np.arange(B)[:, None]; ti = np.arange(T)[None, :]
        # --- score 쪽 (softmax 역전파). dp_vocab 은 정답 위치에만 u*g 이므로 간단해진다
        coef = u * g[:, :, 0]                                       # (B,T)
        dscore = -pv * (coef * pv[bi, ti, y])[:, :, None]
        dscore[bi, ti, y] += coef * pv[bi, ti, y]
        # --- 게이트 쪽
        dg = u * (pv[bi, ti, y] - pc[bi, ti, y])
        dz = (dg * g[:, :, 0] * (1.0 - g[:, :, 0]))[:, :, None]
        # --- 어텐션 가중치 쪽: 입력 글자가 정답과 같은 위치로만 기울기가 흐른다
        hit = (xs_enc[:, None, :] == y[:, :, None])                 # (B,T_dec,T_enc)
        da = hit * (u * (1.0 - g[:, :, 0]))[:, :, None]
        return dscore, dz, da.astype(a.dtype)
