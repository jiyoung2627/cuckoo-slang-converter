"""문자 단위 어휘, 패딩, 미니배치.

패딩 규칙 (Ch07 7.2.3 / 7.4.1):
  * 입력(source)은 '왼쪽' 패딩 -> 마지막 시각이 항상 진짜 글자라서 인코더의 마지막 h가 오염되지 않는다.
  * 정답(target)은 '오른쪽' 패딩, 패딩 위치의 정답은 -1(손실 무시).
  * perm : 패딩은 제자리, 진짜 글자만 뒤집는 순열 -> 입력 반전(Reverse)과 양방향 인코더에 사용.
"""
import csv
import numpy as np

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ['<pad>', '<unk>', '<bos>', '<eos>']


class Vocab:
    def __init__(self, chars):
        self.itos = SPECIALS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts):
        return cls(sorted(set(''.join(texts))))

    @classmethod
    def from_sources(cls, data_dir):
        """어휘를 '데이터 생성 자원'(사전 + 문장 풀 + 절 틀 + 말머리/말꼬리)에서 미리 정한다.

        테스트 문장을 보고 만드는 게 아니다. 한국어 음절은 미리 정할 수 있는 닫힌 집합이므로
        배포 시에도 같은 방식으로 어휘를 고정한다. 이렇게 하지 않으면 테스트 문장의 2~3할에
        '학습에 없던 글자'가 들어가 EM이 원천적으로 0이 된다.
        """
        import csv as _csv, os as _os
        from build_data import PREFIXES, SUFFIXES
        buf = [''.join(PREFIXES), ''.join(SUFFIXES), '0123456789?!.,~;:()%&/\'"-_ ']
        with open(_os.path.join(data_dir, 'lexicon.csv'), encoding='utf-8') as f:
            for r in _csv.DictReader(f):
                buf += [r['slang'], r['standard']]
        for name in ('carriers.txt', 'frames.tsv'):
            with open(_os.path.join(data_dir, name), encoding='utf-8') as f:
                buf.append(f.read())
        chars = set(''.join(buf)) - {'\n', '\t'}
        chars |= {'{', '}', 'X', 'Y'}
        return cls(sorted(chars))

    def encode(self, s):
        return [self.stoi.get(c, UNK) for c in s]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > EOS:
                out.append(self.itos[i])
        return ''.join(out)

    def __len__(self):
        return len(self.itos)


def load_rows(path, splits=None):
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if splits is None or r['split'] in splits]


def make_perm(lengths, T):
    """각 샘플: 왼쪽 패딩 p = T-len. 위치 k<p 는 제자리, k>=p 는 T-1-(k-p)."""
    k = np.arange(T)[None, :]
    p = (T - np.asarray(lengths))[:, None]
    return np.where(k < p, k, T - 1 - (k - p)).astype(np.int64)


def collate(src_texts, tgt_texts, vocab, reverse=False, max_src=None):
    src = [vocab.encode(s)[:max_src] if max_src else vocab.encode(s) for s in src_texts]
    B = len(src)
    T = max(len(s) for s in src)
    xs = np.zeros((B, T), dtype=np.int64)
    lens = np.array([len(s) for s in src])
    for i, s in enumerate(src):
        xs[i, T - len(s):] = s                       # 왼쪽 패딩
    perm = make_perm(lens, T)
    mask = xs != PAD
    if reverse:                                      # Ch07 입력 반전 기법
        xs = np.take_along_axis(xs, perm, axis=1)
    ts_in = ts_out = None
    if tgt_texts is not None:
        tgt = [vocab.encode(t) for t in tgt_texts]
        L = max(len(t) for t in tgt) + 1
        ts_in = np.zeros((B, L), dtype=np.int64)
        ts_out = np.full((B, L), -1, dtype=np.int64)
        for i, t in enumerate(tgt):
            ts_in[i, :len(t) + 1] = [BOS] + t
            ts_out[i, :len(t) + 1] = t + [EOS]
    return xs, ts_in, ts_out, perm, mask


def batches(rows, vocab, batch_size, rng, reverse=False, shuffle=True):
    """길이가 비슷한 문장끼리 묶어서(버킷팅) 패딩과 계산량을 줄인다."""
    idx = np.arange(len(rows))
    keys = np.array([len(r['src']) + (rng.random() * 6 if shuffle else 0) for r in rows])
    idx = idx[np.argsort(keys)]
    chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if shuffle:
        rng.shuffle(chunks)
    for ch in chunks:
        yield collate([rows[i]['src'] for i in ch], [rows[i]['tgt'] for i in ch], vocab, reverse), ch
