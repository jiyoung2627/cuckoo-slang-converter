"""seq2seq 계열 모델 4종 (같은 데이터/하이퍼파라미터로 비교하기 위한 ablation 사다리).

    kind='seq2seq'       Ch07  Encoder(마지막 h만) -> Decoder
    kind='peeky'         Ch07  Peeky Decoder (h를 LSTM/Affine 모두에 전달)
    kind='attention'     Ch08  AttentionEncoder(모든 hs) + AttentionDecoder
    kind='attention_bi'  Ch08 8.4.1 양방향 LSTM Encoder (책은 개념만 설명, 구현은 없음)
    kind='copy'          [우리가 바꾼 핵심]  어텐션 가중치를 '입력 글자를 그대로 복사할 확률'로도 사용
    kind='copy_bi'       복사 + 양방향 Encoder

 비교의 공정성: 디코더 은닉 크기 H는 모두 같다. 양방향은 방향당 H/2 로 두어 연결(concat)하면 H.
"""
import numpy as np
from .layers import (TimeEmbedding, TimeLSTM, TimeAffine, TimeSoftmaxWithLoss,
                     TimeAttention, CopyMixLoss)

KINDS = ('seq2seq', 'peeky', 'attention', 'attention_bi', 'copy', 'copy_bi')
_SPEC = {'seq2seq': (False, 'plain'), 'peeky': (False, 'peeky'),
         'attention': (False, 'attention'), 'attention_bi': (True, 'attention'),
         'copy': (False, 'copy'), 'copy_bi': (True, 'copy')}


def _lstm_params(D, H, rng, dt):
    Wx = (rng.standard_normal((D, 4 * H)) / np.sqrt(D)).astype(dt)
    Wh = (rng.standard_normal((H, 4 * H)) / np.sqrt(H)).astype(dt)
    b = np.zeros(4 * H, dtype=dt)
    b[:H] = 1.0                      # forget gate bias = 1 (기억을 기본으로 유지)
    return Wx, Wh, b


def _gather_time(x, perm):
    """시간축 재배열. perm은 '패딩은 제자리, 실제 글자만 뒤집는' 대합(involution)이라 역전파도 같은 연산."""
    return np.take_along_axis(x, perm[:, :, None], axis=1)


class Encoder:
    def __init__(self, V, E, H, bi, rng, dt):
        self.bi = bi
        self.embed = TimeEmbedding((rng.standard_normal((V, E)) / 100).astype(dt))
        if not bi:
            self.lstm = TimeLSTM(*_lstm_params(E, H, rng, dt))
            self.layers = [self.embed, self.lstm]
        else:
            assert H % 2 == 0
            self.Hh = H // 2
            self.lstm = TimeLSTM(*_lstm_params(E, self.Hh, rng, dt))       # 왼쪽 -> 오른쪽
            self.lstm_b = TimeLSTM(*_lstm_params(E, self.Hh, rng, dt))     # 오른쪽 -> 왼쪽
            self.layers = [self.embed, self.lstm, self.lstm_b]

    def forward(self, xs, perm):
        emb = self.embed.forward(xs)
        if not self.bi:
            hs = self.lstm.forward(emb)
            return hs, hs[:, -1]
        hs_f = self.lstm.forward(emb)
        hs_br = self.lstm_b.forward(_gather_time(emb, perm))               # 뒤집어서 읽기
        hs_b = _gather_time(hs_br, perm)                                   # 원래 위치로 되돌려 정렬
        hs = np.concatenate([hs_f, hs_b], axis=2)
        h = np.concatenate([hs_f[:, -1], hs_br[:, -1]], axis=1)            # 각 방향이 문장 전체를 읽은 상태
        return hs, h

    def backward(self, dhs, dh, perm):
        if not self.bi:
            dhs = dhs.copy()
            dhs[:, -1] += dh
            dxs, _, _ = self.lstm.backward(dhs)
            self.embed.backward(dxs)
            return
        Hh = self.Hh
        dhs_f = dhs[:, :, :Hh].copy()
        dhs_br = _gather_time(dhs[:, :, Hh:], perm).copy()
        dhs_f[:, -1] += dh[:, :Hh]
        dhs_br[:, -1] += dh[:, Hh:]
        demb_f, _, _ = self.lstm.backward(dhs_f)
        demb_r, _, _ = self.lstm_b.backward(dhs_br)
        self.embed.backward(demb_f + _gather_time(demb_r, perm))


class Decoder:
    """mode: 'plain'(Ch07) | 'peeky'(Ch07) | 'attention'(Ch08) | 'copy'(우리가 추가)"""

    def __init__(self, V, E, H, mode, rng, dt):
        self.mode, self.H = mode, H
        self.uses_attn = mode in ('attention', 'copy')
        self.embed = TimeEmbedding((rng.standard_normal((V, E)) / 100).astype(dt))
        d_in = E + (H if mode == 'peeky' else 0)
        self.lstm = TimeLSTM(*_lstm_params(d_in, H, rng, dt))
        d_out = H if mode == 'plain' else 2 * H
        self.affine = TimeAffine((rng.standard_normal((d_out, V)) / np.sqrt(d_out)).astype(dt),
                                 np.zeros(V, dtype=dt))
        self.attn = TimeAttention() if self.uses_attn else None
        self.layers = [self.embed, self.lstm, self.affine]
        if mode == 'copy':
            # 복사 게이트: [맥락벡터 c ; 디코더 은닉 h] -> 스칼라 z -> sigmoid
            self.gate = TimeAffine((rng.standard_normal((d_out, 1)) / np.sqrt(d_out)).astype(dt),
                                   np.zeros(1, dtype=dt))
            self.layers.append(self.gate)

    def forward(self, ts_in, enc_hs, h, mask):
        B, T = ts_in.shape
        emb = self.embed.forward(ts_in)
        if self.mode == 'peeky':
            hrep = np.repeat(h[:, None, :], T, axis=1)
            dec_hs = self.lstm.forward(np.concatenate([hrep, emb], axis=2), h0=h)
            out = np.concatenate([hrep, dec_hs], axis=2)
        else:
            dec_hs = self.lstm.forward(emb, h0=h)
            if self.uses_attn:
                c = self.attn.forward(enc_hs, dec_hs, mask)
                out = np.concatenate([c, dec_hs], axis=2)
            else:
                out = dec_hs
        score = self.affine.forward(out)
        if self.mode == 'copy':
            g = 1.0 / (1.0 + np.exp(-self.gate.forward(out)))      # (B,T,1)
            self._g = g
            return score, g, self.attn.attention_weight
        return score

    def backward(self, dscore, dz=None, da=None):
        H = self.H
        dout = self.affine.backward(dscore)
        if self.mode == 'copy':
            dout = dout + self.gate.backward(dz)
        denc_hs = None
        dh_extra = 0
        if self.mode == 'plain':
            d_dec = dout
        elif self.mode == 'peeky':
            dh_extra = dout[:, :, :H].sum(axis=1)
            d_dec = dout[:, :, H:]
        else:
            dc, d_dec = dout[:, :, :H], dout[:, :, H:]
            denc_hs, ddec_attn = self.attn.backward(dc, da)
            d_dec = d_dec + ddec_attn
        dlstm_in, dh0, _ = self.lstm.backward(d_dec)
        if self.mode == 'peeky':
            dh_extra = dh_extra + dlstm_in[:, :, :H].sum(axis=1)
            dlstm_in = dlstm_in[:, :, H:]
        self.embed.backward(dlstm_in)
        return denc_hs, dh0 + dh_extra

    def generate(self, enc_hs, h_enc, mask, bos, eos, max_len, xs_enc=None, V=None):
        """탐욕(greedy) 디코딩 (Ch07: 확률 샘플링 대신 argmax). 어텐션 가중치도 함께 반환."""
        B = h_enc.shape[0]
        W_emb = self.embed.params[0]
        Wa, ba = self.affine.params
        h, c = h_enc, np.zeros_like(h_enc)
        tok = np.full(B, bos, dtype=np.int64)
        done = np.zeros(B, dtype=bool)
        out = np.zeros((B, max_len), dtype=np.int64)
        att = (np.zeros((B, max_len, enc_hs.shape[1]), dtype=np.float32)
               if self.uses_attn else None)
        for t in range(max_len):
            x = W_emb[tok]
            if self.mode == 'peeky':
                x = np.concatenate([h_enc, x], axis=1)
            h, c = self.lstm.step(x, h, c)
            if self.uses_attn:
                s = np.einsum('bh,bsh->bs', h, enc_hs)
                s = np.where(mask, s, -1e9)
                s = s - s.max(axis=1, keepdims=True)
                a = np.exp(s)
                a /= a.sum(axis=1, keepdims=True)
                feat = np.concatenate([np.einsum('bs,bsh->bh', a, enc_hs), h], axis=1)
                att[:, t] = a
            elif self.mode == 'peeky':
                feat = np.concatenate([h_enc, h], axis=1)
            else:
                feat = h
            score = feat @ Wa + ba
            if self.mode == 'copy':
                sc = score - score.max(axis=1, keepdims=True)
                pv = np.exp(sc); pv /= pv.sum(axis=1, keepdims=True)
                g = 1.0 / (1.0 + np.exp(-(feat @ self.gate.params[0] + self.gate.params[1])))
                P = g * pv
                np.add.at(P, (np.arange(B)[:, None], xs_enc), (1.0 - g) * a)
                tok = P.argmax(axis=1)
            else:
                tok = score.argmax(axis=1)
            tok = np.where(done, 0, tok)          # 끝난 문장은 pad(0)로 채움
            out[:, t] = tok
            done |= tok == eos
            if done.all():
                break
        return out, att


class Seq2seq:
    def __init__(self, vocab_size, E=64, H=128, kind='attention', seed=0, dtype=np.float32):
        assert kind in KINDS
        rng = np.random.default_rng(seed)
        self.kind, self.V, self.E, self.H, self.dtype = kind, vocab_size, E, H, dtype
        bi, mode = _SPEC[kind]
        self.mode = mode
        self.enc = Encoder(vocab_size, E, H, bi, rng, dtype)
        self.dec = Decoder(vocab_size, E, H, mode, rng, dtype)
        self.loss_layer = CopyMixLoss() if mode == 'copy' else TimeSoftmaxWithLoss()
        self.params, self.grads = [], []
        for layer in self.enc.layers + self.dec.layers:
            self.params += layer.params
            self.grads += layer.grads

    def forward(self, xs, ts_in, ts_out, perm, mask):
        enc_hs, h = self.enc.forward(xs, perm)
        self._Te = enc_hs.shape[1]
        if self.mode == 'copy':
            score, g, a = self.dec.forward(ts_in, enc_hs, h, mask)
            return self.loss_layer.forward(score, g, a, xs, ts_out)
        score = self.dec.forward(ts_in, enc_hs, h, mask)
        return self.loss_layer.forward(score, ts_out)

    def backward(self, perm):
        if self.mode == 'copy':
            dscore, dz, da = self.loss_layer.backward()
            denc_hs, dh = self.dec.backward(dscore, dz, da)
        else:
            denc_hs, dh = self.dec.backward(self.loss_layer.backward())
        if denc_hs is None:
            denc_hs = np.zeros((dh.shape[0], self._Te, dh.shape[1]), dtype=dh.dtype)
        self.enc.backward(denc_hs, dh, perm)

    def generate(self, xs, perm, mask, bos, eos, max_len):
        enc_hs, h = self.enc.forward(xs, perm)
        return self.dec.generate(enc_hs, h, mask, bos, eos, max_len, xs_enc=xs, V=self.V)
