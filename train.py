"""학습 스크립트.

    python train.py --kind attention --epochs 12
    python train.py --kind attention_bi --epochs 12        # 우리가 바꾼 모델
"""
import argparse, os, sys, time, json, csv, math
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nn.models import Seq2seq, KINDS
from nn.optim import Adam, clip_grads
from nn.data import Vocab, load_rows, batches
from nn.evalutil import translate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='attention', choices=KINDS)
    ap.add_argument('--data', default=os.path.join(HERE, 'data', 'parallel.csv'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'ckpt'))
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--E', type=int, default=64)
    ap.add_argument('--H', type=int, default=128)
    ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_reverse', action='store_true', help='입력 반전(Ch07)을 끈다')
    ap.add_argument('--max_train', type=int, default=0, help='디버그용: 학습 문장 수 제한')
    ap.add_argument('--time_budget', type=float, default=0, help='초 단위. 넘으면 학습 중단')
    a = ap.parse_args()

    reverse = not a.no_reverse
    train = load_rows(a.data, {'train'}); dev = load_rows(a.data, {'dev'})
    dev_new = load_rows(a.data, {'dev_new'})
    if a.max_train:
        train = train[:a.max_train]
    vocab = Vocab.from_sources(os.path.join(HERE, 'data'))
    model = Seq2seq(len(vocab), a.E, a.H, a.kind, a.seed)
    opt = Adam(model.params, a.lr)
    rng = np.random.default_rng(a.seed)
    nparam = sum(p.size for p in model.params)
    print(f'kind={a.kind} vocab={len(vocab)} params={nparam:,} train={len(train)} dev={len(dev)} reverse={reverse}', flush=True)

    out_dir = os.path.join(a.out, a.kind); os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(a.out, f'log_{a.kind}.csv')
    log = open(log_path, 'w', newline='', encoding='utf-8'); lw = csv.writer(log)
    lw.writerow(['epoch', 'train_loss', 'dev_loss', 'dev_EM', 'devnew_EM', 'sec'])
    dev_sub = dev[:250]
    devnew_sub = dev_new[:250]
    best, t0 = -1, time.time()
    total_steps = a.epochs * math.ceil(len(train) / a.bs); step = 0
    for ep in range(1, a.epochs + 1):
        tl, nb = 0.0, 0
        for (xs, ti, to, perm, mask), _ in batches(train, vocab, a.bs, rng, reverse):
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / total_steps)) + 1e-5   # cosine decay
            loss = model.forward(xs, ti, to, perm, mask)
            model.backward(perm)
            clip_grads(model.grads, a.clip)
            opt.update(model.params, model.grads, lr)
            tl += loss; nb += 1; step += 1
            if step % 20 == 0:
                print(f'  ep{ep} step{step}/{total_steps} loss={loss:.3f} {time.time()-t0:.0f}s', flush=True)
        dl, dn = 0.0, 0
        for (xs, ti, to, perm, mask), _ in batches(dev, vocab, 128, rng, reverse, shuffle=False):
            dl += model.forward(xs, ti, to, perm, mask); dn += 1
        def em_of(sub):
            pr = translate(model, vocab, [r['src'] for r in sub], reverse)
            return 100 * float(np.mean([p == r['tgt'] for p, r in zip(pr, sub)]))
        em, em_new = em_of(dev_sub), em_of(devnew_sub)
        sec = time.time() - t0
        print(f'[ep {ep:2d}] train_loss={tl/nb:.4f} dev_loss={dl/dn:.4f} dev_EM={em:.1f}% devnew_EM={em_new:.1f}% ({sec:.0f}s)', flush=True)
        lw.writerow([ep, f'{tl/nb:.4f}', f'{dl/dn:.4f}', f'{em:.1f}', f'{em_new:.1f}', f'{sec:.0f}']); log.flush()
        if em_new >= best:          # 처음 보는 문맥에서의 성능으로 모델을 고른다
            em = em_new
            best = em
            np.savez(os.path.join(out_dir, 'model.npz'), *model.params)
            with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
                json.dump(dict(kind=a.kind, E=a.E, H=a.H, reverse=reverse, itos=vocab.itos, best_devnew_EM=best, epoch=ep), f, ensure_ascii=False)
        if a.time_budget and sec > a.time_budget:
            print('time budget reached - stop'); break
    print(f'done. best devnew EM={best:.1f}%  -> {out_dir}')


if __name__ == '__main__':
    main()
