"""학습 곡선 그림 (발표 자료용).

    python plot_curves.py
"""
import os, csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.family'] = ['AppleGothic', 'Malgun Gothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
KINDS = ['seq2seq', 'peeky', 'attention', 'attention_bi']
COLORS = {'seq2seq': '#9aa0a6', 'peeky': '#4a7ebb', 'attention': '#e08a3c', 'attention_bi': '#2e7d4f'}


def main():
    logs = {}
    for k in KINDS:
        p = os.path.join(HERE, 'results', 'ckpt', f'log_{k}.csv')
        if os.path.exists(p):
            logs[k] = list(csv.DictReader(open(p, encoding='utf-8')))
    if not logs:
        sys.exit('로그가 없습니다. 먼저 train.py를 실행하세요.')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for k, rows in logs.items():
        ep = [int(r['epoch']) for r in rows]
        axes[0].plot(ep, [float(r['train_loss']) for r in rows], color=COLORS[k], label=k)
        axes[1].plot(ep, [float(r['dev_loss']) for r in rows], color=COLORS[k], label=k)
        axes[2].plot(ep, [float(r['dev_EM']) for r in rows], color=COLORS[k], ls='--', alpha=0.55)
        axes[2].plot(ep, [float(r['devnew_EM']) for r in rows], color=COLORS[k], label=k)
    for ax, t, yl in zip(axes, ['학습 손실', '검증 손실', '정확도 EM (%)'],
                         ['loss', 'loss', 'EM (%)']):
        ax.set_title(t); ax.set_xlabel('epoch'); ax.set_ylabel(yl); ax.grid(alpha=0.25)
    axes[2].set_title('EM: 실선=처음 보는 문맥, 점선=학습 문맥')
    axes[0].legend(fontsize=9)
    plt.tight_layout()
    out = os.path.join(HERE, 'results', 'curves.png')
    plt.savefig(out, dpi=150)
    print('saved', out)


if __name__ == '__main__':
    main()
