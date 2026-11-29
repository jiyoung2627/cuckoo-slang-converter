"""번역(생성) 함수와 지표, 기준선(복사 / 사전 규칙)."""
import os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from build_data import josa, ALT_PAIRS, JOSA_ALT, JOSA_FIX  # noqa: E402
from nn.data import collate, BOS, EOS, UNK  # noqa: E402


def _decode_with_copy(ids, att, src, perm, T, itos):
    """<unk>가 나오면 어텐션이 가장 크게 가리킨 입력 위치의 '원래 글자'를 그대로 가져온다.

    (pointer 계열의 표준적인 UNK 복원. 어휘에 없는 글자 - 이모지, 드문 음절 - 를 살릴 수 있다.)
    왼쪽 패딩이 p = T - len(src) 이고, reverse를 쓴 경우 인코더 위치 j 는 원문 위치 perm[j] 이다.
    """
    p = T - len(src)
    out = []
    for t, i in enumerate(ids):
        i = int(i)
        if i == EOS:
            break
        if i > EOS:
            out.append(itos[i])
        elif i == UNK:
            k = int(perm[int(att[t].argmax())]) - p
            if 0 <= k < len(src):
                out.append(src[k])
    return ''.join(out)


def translate(model, vocab, srcs, reverse=False, bs=128, max_len=None, want_attn=False):
    """srcs(list[str]) -> 출력 문자열 리스트 (길이순 정렬로 속도 확보 후 원래 순서로 복원)."""
    use_copy = getattr(model, 'mode', None) == 'copy'
    order = np.argsort([len(s) for s in srcs])
    outs = [None] * len(srcs)
    attn = {}
    for i in range(0, len(srcs), bs):
        ids = order[i:i + bs]
        batch = [srcs[j] for j in ids]
        xs, _, _, perm, mask = collate(batch, None, vocab, reverse)
        # 표준어 풀이가 길어질 수 있으니 넉넉히, 그러나 무한 반복은 막는다
        ml = max_len or int(max(len(s) for s in batch) * 2.5) + 20
        gen, att = model.generate(xs, perm, mask, BOS, EOS, ml)
        T = xs.shape[1]
        for k, j in enumerate(ids):
            if use_copy and att is not None:
                outs[j] = _decode_with_copy(gen[k], att[k], srcs[j], perm[k], T, vocab.itos)
            else:
                outs[j] = vocab.decode(gen[k])
            if want_attn and att is not None:
                attn[j] = (att[k], mask[k])
    return (outs, attn) if want_attn else outs


def levenshtein(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def metrics(rows, preds):
    n = len(rows)
    em = cer_num = cer_den = 0
    span_ok = span_all = left = halluc = 0
    for r, p in zip(rows, preds):
        tgt = r['tgt']
        em += p == tgt
        cer_num += levenshtein(p, tgt); cer_den += len(tgt)
        for sp in [s for s in r['tgt_spans'].split('|') if s]:
            span_all += 1; span_ok += sp in p
        sl = [s for s in r['slang'].split('|') if s]
        left += any(s in p for s in sl)                       # 신조어가 출력에 그대로 남음
        halluc += any(c not in set(r['src']) | set(tgt) for c in p)   # 입력/정답에 없는 글자 생성
    return dict(n=n, EM=100 * em / n, CER=100 * cer_num / max(cer_den, 1),
                span_acc=100 * span_ok / span_all if span_all else float('nan'),
                slang_left=100 * left / n, halluc=100 * halluc / n)


# ------------------------------------------------------------------ 기준선
def copy_baseline(srcs):
    return list(srcs)


class RuleBaseline:
    """사전(lexicon) 완전일치 치환 + 조사 보정. '신조어가 사전에 있고 철자가 정확하면' 사실상 정답."""

    def __init__(self, lex):
        self.lex = lex
        names = sorted(lex, key=len, reverse=True)
        j = "|".join(sorted(set(JOSA_ALT + JOSA_FIX), key=len, reverse=True))
        self.pat = re.compile(r"(?<![가-힣A-Za-z0-9])(" + "|".join(map(re.escape, names)) + r")(" + j + r")?(?![가-힣])")

    def __call__(self, text):
        def rep(m):
            std = self.lex[m.group(1)]
            jo = m.group(2) or ""
            if jo in ALT_PAIRS:
                jo = josa(std, ALT_PAIRS[jo])
            return std + jo
        return self.pat.sub(rep, text)
