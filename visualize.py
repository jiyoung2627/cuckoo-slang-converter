"""어텐션 가중치 시각화 (Ch08 8.3.3).  출력 글자(행)가 입력의 어느 글자(열)를 보는지.

    python visualize.py --kind attention_bi --text "오운완을 인증합니다ㅋㅋ"
"""
import argparse, os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import load_model
from nn.data import collate, BOS, EOS

plt.rcParams['font.family'] = ['AppleGothic', 'Malgun Gothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def attention_map(kind, text):
    m, vocab, reverse, _ = load_model(kind)
    xs, _, _, perm, mask = collate([text], None, vocab, reverse)
    gen, att = m.generate(xs, perm, mask, BOS, EOS, 100)
    ids = list(gen[0]); n_out = ids.index(EOS) + 1 if EOS in ids else len(ids)
    out_chars = [vocab.itos[i] if i > EOS else '<eos>' for i in ids[:n_out]]
    a = att[0, :n_out]                                            # (출력, 입력-위치)
    if reverse:                                                   # 입력을 뒤집어 넣었으니 원래 순서로 되돌림
        a = np.take_along_axis(a, perm[0][None, :].repeat(a.shape[0], 0), axis=1)
    real = np.take_along_axis(mask[0][None], perm[0][None], axis=1)[0] if reverse else mask[0]
    a = a[:, real]
    return list(text), out_chars, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='attention_bi')
    ap.add_argument('--text', default='오운완을 인증합니다ㅋㅋ')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    src, out, att = attention_map(a.kind, a.text)
    fig, ax = plt.subplots(figsize=(max(5, len(src) * 0.38), max(4, len(out) * 0.34)))
    ax.imshow(att, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(len(src))); ax.set_xticklabels(src)
    ax.set_yticks(range(len(out))); ax.set_yticklabels(out)
    ax.set_xlabel('입력 (신조어 문장)'); ax.set_ylabel('출력 (표준어)')
    ax.set_title(f'{a.kind} attention')
    plt.tight_layout()
    path = a.out or os.path.join(HERE, 'results', f'attention_{a.kind}.png')
    plt.savefig(path, dpi=150)
    print('saved', path, '|', ''.join(c for c in out if c != '<eos>'))


if __name__ == '__main__':
    main()
