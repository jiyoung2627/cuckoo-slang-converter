"""손으로 유도한 역전파가 맞는지 수치 미분(중앙 차분)과 비교한다. 학습 전에 반드시 통과해야 한다.

    python tests/test_gradients.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nn.models import Seq2seq, KINDS
from nn.layers import TimeAttention
from nn.data import Vocab, collate


def rel_err(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max(), np.abs(b).max(), 1e-12)


def test_attention_matches_naive_loops():
    """einsum 구현이 책 식(내적 -> softmax -> 가중합)을 for문으로 쓴 것과 같은지."""
    rng = np.random.default_rng(0)
    B, Te, Td, H = 2, 5, 3, 4
    enc = rng.standard_normal((B, Te, H)); dec = rng.standard_normal((B, Td, H))
    mask = np.ones((B, Te), bool); mask[0, :2] = False
    att = TimeAttention(); c = att.forward(enc, dec, mask)
    ref = np.zeros_like(c)
    for b in range(B):
        for t in range(Td):
            s = np.array([dec[b, t] @ enc[b, k] if mask[b, k] else -1e9 for k in range(Te)])
            a = np.exp(s - s.max()); a /= a.sum()
            ref[b, t] = sum(a[k] * enc[b, k] for k in range(Te))
    print(f"[attention vs naive loop] rel_err={rel_err(c, ref):.2e}")
    assert rel_err(c, ref) < 1e-9


def check_model(kind):
    texts_src = ['오운완을 했어', '갓생이 뭐야', '헐 케바케', '점메추']
    texts_tgt = ['오늘 운동 완료를 했어', '모범적이고 부지런한 삶이 뭐야', '헐 경우에 따라 다른 것', '점심 메뉴 추천']
    v = Vocab.build(texts_src + texts_tgt)
    xs, ts_in, ts_out, perm, mask = collate(texts_src, texts_tgt, v, reverse=False)
    m = Seq2seq(len(v), E=6, H=8, kind=kind, seed=1, dtype=np.float64)
    loss = m.forward(xs, ts_in, ts_out, perm, mask)
    m.backward(perm)
    worst = 0.0
    rng = np.random.default_rng(3)
    for pi, (p, g) in enumerate(zip(m.params, m.grads)):
        ana = g.copy()
        gmax = max(np.abs(g).max(), 1e-6)       # 이 파라미터의 기울기 크기 (작은 값끼리의 상대오차 착시 방지)
        flat = p.reshape(-1)
        n_check = min(8, flat.size)
        for j in rng.choice(flat.size, n_check, replace=False):
            old = flat[j]
            eps = 1e-5
            flat[j] = old + eps; lp = m.forward(xs, ts_in, ts_out, perm, mask)
            flat[j] = old - eps; lm = m.forward(xs, ts_in, ts_out, perm, mask)
            flat[j] = old
            num = (lp - lm) / (2 * eps)
            a = ana.reshape(-1)[j]
            worst = max(worst, abs(num - a) / gmax)   # 버그가 있으면 ~1, 정상이면 ~1e-7
    print(f"[gradcheck {kind:13s}] loss={loss:.4f}  params={len(m.params)}  worst_rel_err={worst:.2e}")
    assert worst < 1e-5, f'{kind}: 기울기 불일치'


def test_perm_is_involution():
    from nn.data import make_perm
    p = make_perm(np.array([3, 5, 1]), 6)
    assert (np.take_along_axis(p, p, axis=1) == np.arange(6)[None]).all()
    print('[perm involution] ok')


if __name__ == '__main__':
    test_perm_is_involution()
    test_attention_matches_naive_loops()
    for k in KINDS:
        check_model(k)
    print('모든 검증 통과')
