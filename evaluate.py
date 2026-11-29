"""모든 모델 + 기준선(복사 / 사전규칙)을 같은 테스트셋들로 평가한다.

    python evaluate.py
출력: results/metrics.csv, results/metrics.md, results/examples.md
"""
import os, sys, csv, json
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nn.models import Seq2seq, KINDS
from nn.data import Vocab, load_rows
from nn.evalutil import translate, metrics, copy_baseline, RuleBaseline

CKPT = os.path.join(HERE, 'results', 'ckpt')
TESTS = [('test_seen', '본 신조어 + 새 문맥'), ('test_variant', '철자 변이(띄어쓰기/늘임)'),
         ('test_unseen', '처음 보는 신조어'), ('test_double', '한 문장에 신조어 2개'),
         ('test_identity', '이미 표준어(바꾸면 안 됨)'), ('test_real', '실제 문장(채굴)'),
         ('test_unseen_real', '실제 문장 + 처음 보는 신조어')]


def load_model(kind):
    d = os.path.join(CKPT, kind)
    cfg = json.load(open(os.path.join(d, 'config.json'), encoding='utf-8'))
    vocab = Vocab([]); vocab.itos = cfg['itos']; vocab.stoi = {c: i for i, c in enumerate(vocab.itos)}
    m = Seq2seq(len(vocab), cfg['E'], cfg['H'], kind)
    z = np.load(os.path.join(d, 'model.npz'))
    for i, p in enumerate(m.params):
        p[...] = z[f'arr_{i}']
    return m, vocab, cfg['reverse'], cfg


def main():
    data = os.path.join(HERE, 'data', 'parallel.csv')
    lex = {}
    with open(os.path.join(HERE, 'data', 'lexicon.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            lex[r['slang']] = r['standard']
    rule = RuleBaseline(lex)
    tests = {t: load_rows(data, {t}) for t, _ in TESTS}
    tests = {t: r for t, r in tests.items() if r}

    systems = {'copy(복사)': lambda srcs: copy_baseline(srcs), 'rule(사전규칙)': lambda srcs: [rule(s) for s in srcs]}
    for k in KINDS:
        if os.path.exists(os.path.join(CKPT, k, 'model.npz')):
            m, v, rev, cfg = load_model(k)
            systems[k] = (lambda m, v, rev: (lambda srcs: translate(m, v, srcs, rev)))(m, v, rev)

    results, examples = [], []
    for name, fn in systems.items():
        for t, rows in tests.items():
            preds = fn([r['src'] for r in rows])
            mt = metrics(rows, preds)
            results.append(dict(system=name, split=t, **mt))
            bad = [(r, p) for r, p in zip(rows, preds) if p != r['tgt']][:4]
            for r, p in bad:
                examples.append((name, t, r['src'], r['tgt'], p))

    with open(os.path.join(HERE, 'results', 'metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)

    md = []
    desc = dict(TESTS)
    for key, title in (('EM', '문장 완전일치 EM (%) ↑'), ('span_acc', '신조어 구간 정확도 (%) ↑'),
                       ('CER', '글자 오류율 CER (%) ↓'), ('halluc', '입력/정답에 없는 글자를 만든 문장 (%) ↓'),
                       ('slang_left', '신조어가 그대로 남은 문장 (%) ↓')):
        md.append(f'### {title}\n')
        sp = list(tests)
        md.append('| 시스템 | ' + ' | '.join(f'{s}<br><sub>{desc[s]} (n={len([1 for r in results if r["split"]==s][:1]) and [r["n"] for r in results if r["split"]==s][0]})</sub>' for s in sp) + ' |')
        md.append('|' + '---|' * (len(sp) + 1))
        for name in systems:
            cells = []
            for s in sp:
                v = [r[key] for r in results if r['system'] == name and r['split'] == s][0]
                cells.append('-' if v != v else f'{v:.1f}')
            md.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        md.append('')
    open(os.path.join(HERE, 'results', 'metrics.md'), 'w', encoding='utf-8').write('\n'.join(md))

    ex = ['# 틀린 예시 (시스템·테스트셋별 최대 4개)\n']
    for name, t, s, g, p in examples:
        if name.startswith('copy'):
            continue
        ex.append(f'- **{name}** / {t}\n  - 입력: {s}\n  - 정답: {g}\n  - 출력: {p}')
    open(os.path.join(HERE, 'results', 'examples.md'), 'w', encoding='utf-8').write('\n'.join(ex))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
