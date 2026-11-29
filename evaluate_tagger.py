"""LSTM 탐지 + 사전 변환 파이프라인을 시험 세트로 평가한다.

시험 세트는 모두 학습에 쓰지 않은 문장이다.
  test_seen / test_real / test_double / test_variant : 아는 신조어 + 처음 보는 문맥
  test_unseen   : 학습에서 통째로 뺀 신조어 57개 (처음 보는 말)
  test_context  : 같은 단어가 신조어/원래 뜻으로 쓰인 예문 (학습에 안 쓴 예문)
  test_identity : 바꿀 말이 없는 표준 문장

비교 대상: 사전만 쓰는 기존 변환기 (matcher.py)
    python evaluate_tagger.py
"""
import json
import os
from collections import Counter, defaultdict

from lstm_pipeline import LSTMConverter
from matcher import Converter, load_lexicon, norm_key
from tagger_common import NOTE_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(HERE, "data", "tagger")
MAXLEN = 128
KNOWN = ["test_seen", "test_real", "test_double", "test_variant"]


def load(name):
    with open(os.path.join(TDIR, f"{name}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def run(conv, items, bs=128):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["text"]))
    out = [None] * len(items)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        res = conv.analyze([items[i]["text"] for i in idx])
        for i, r in zip(idx, res):
            out[i] = r
    return out


def prf(tp, fp, fn):
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9)


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    import sys
    ckpt = sys.argv[sys.argv.index("--ckpt") + 1] if "--ckpt" in sys.argv else None
    lstm = LSTMConverter(ckpt=ckpt) if ckpt else LSTMConverter()
    if "--web" in sys.argv:                       # 웹(tagger.js)과 같은 8비트 가중치로 평가
        from export_web_model import quantized_copy
        lstm.model = quantized_copy(lstm.model)
    base = Converter(fuzzy=True)
    hold = json.load(open(os.path.join(TDIR, "holdout.json"), encoding="utf-8"))
    hold_note = set(hold["hold_note"])
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    rows = {}
    note_conf = Counter()            # (정답, 예측)
    note_hold = Counter()
    std_sents = []

    say("LSTM 탐지 + 사전 변환 평가 (모두 학습에 쓰지 않은 문장)")
    say("")
    say(f"{'시험 세트':14s} {'문장':>5s} {'탐지 정밀도':>9s} {'탐지 재현율':>9s} {'탐지 F1':>8s} "
        f"{'변환 정확도':>9s} {'사전만(기존)':>10s}")
    for split in KNOWN + ["test_unseen"]:
        items = load(split)
        preds = run(lstm, items)
        tp = fp = fn = 0
        em = em_base = n_em = 0
        for it, pr in zip(items, preds):
            g = {(s, e): (n, sl) for s, e, sl, n, *_ in it["spans"] if e <= MAXLEN}
            p = {(f["start"], f["end"]): f for f in pr["spans"]}
            tp += len(g.keys() & p.keys()); fp += len(p.keys() - g.keys()); fn += len(g.keys() - p.keys())
            for key in g.keys() & p.keys():
                gold_note = NOTE_NAMES[g[key][0]]
                note_conf[(gold_note, p[key]["note"])] += 1
                if g[key][1] in hold_note:
                    note_hold[(gold_note, p[key]["note"])] += 1
            if it["tgt"] is not None and len(it["text"]) <= MAXLEN:
                n_em += 1
                em += pr["result"] == it["tgt"]
                em_base += base.convert(it["text"]) == it["tgt"]
                std_sents.append(it["tgt"])
        P, R, F = prf(tp, fp, fn)
        rows[split] = (len(items), P, R, F, em / max(n_em, 1), em_base / max(n_em, 1), n_em)
        say(f"{split:14s} {len(items):5d} {pct(P):>9s} {pct(R):>9s} {pct(F):>8s} "
            f"{pct(em / max(n_em, 1)):>9s} {pct(em_base / max(n_em, 1)):>10s}")

    # 아는 신조어 전체 합계
    tot = Counter()
    for split in KNOWN:
        n, P, R, F, e1, e0, ne = rows[split]
        tot["n"] += ne; tot["em"] += e1 * ne; tot["em0"] += e0 * ne
    say("")
    say(f"아는 신조어 문장 전체 ({tot['n']}문장)  변환 정확도  LSTM {pct(tot['em'] / tot['n'])}  /  사전만 {pct(tot['em0'] / tot['n'])}")

    # ── 문맥 판단 + 뜻 선택
    items = load("test_context")
    preds = run(lstm, items)
    per_word = defaultdict(lambda: [0, 0])
    ok = ok_base = em = 0
    sense_ok = sense_n = 0
    for it, pr in zip(items, preds):
        w, kind = it["meta"]["word"], it["meta"]["kind"]
        wkey = norm_key(w)
        hit = [f for f in pr["spans"] if norm_key(f["surface"].replace(" ", "")) == wkey]
        if kind == "L":
            good = not hit
        else:
            gs, ge = it["spans"][0][0], it["spans"][0][1]
            good = any(f["start"] == gs and f["end"] == ge for f in hit)
            if good and w in ("각", "딜", "힐"):
                sense_n += 1
                sense_ok += hit[0]["sense"] == int(kind)
        ok += good
        per_word[w][0] += good; per_word[w][1] += 1
        em += pr["result"] == it["tgt"]
        ok_base += base.convert(it["text"]) == it["tgt"]
    say("")
    say(f"문맥 판단 ({len(items)}문장: 같은 단어가 신조어일 때는 바꾸고, 원래 뜻일 때는 그대로 두는가)")
    say(f"  LSTM 판단 정확도 {pct(ok / len(items))}   변환 정확도 {pct(em / len(items))}   사전만(기존) {pct(ok_base / len(items))}")
    say("  단어별: " + "  ".join(f"{w} {a}/{b}" for w, (a, b) in sorted(per_word.items())))
    say(f"뜻 선택 (각·딜·힐, 바르게 찾은 {sense_n}건 중) 정확도 {pct(sense_ok / max(sense_n, 1))}")

    # ── 표현 분류
    say("")
    say("표현 분류 (바르게 찾은 신조어 구간 기준)")
    allc = sum(note_conf.values())
    acc = sum(v for (g, p), v in note_conf.items() if g == p) / max(allc, 1)
    say(f"  전체 정확도 {pct(acc)} ({allc}구간)")
    for cls in ("주의", "비하"):
        n = sum(v for (g, p), v in note_conf.items() if g == cls)
        r = note_conf[(cls, cls)] / max(n, 1)
        npred = sum(v for (g, p), v in note_conf.items() if p == cls)
        pr_ = note_conf[(cls, cls)] / max(npred, 1)
        say(f"  {cls}: 재현율 {pct(r)} ({note_conf[(cls, cls)]}/{n})  정밀도 {pct(pr_)}")
    full = "--full" in sys.argv       # 시험용 단어까지 학습한 웹용 모델: '처음 보는 단어' 항목은 잴 수 없다
    n_h = sum(note_hold.values())
    if not full:
        say(f"  학습에서 뺀 비하·주의 표현 6개({', '.join(sorted(hold_note))}): "
            f"바르게 분류 {sum(v for (g, p), v in note_hold.items() if g == p)}/{n_h}")

    # ── 처음 보는 신조어 감지 (사전에도 없다고 가정)
    items = load("test_unseen") if not full else []
    held = set(hold["hold_general"]) | set(hold["orig_unseen"]) | hold_note
    lex, notes = load_lexicon(with_notes=True)
    small = {k: v for k, v in lex.items() if k not in held}
    lstm_small = LSTMConverter(ckpt=ckpt, lexicon=small, notes={k: notes[k] for k in small}) if ckpt \
        else LSTMConverter(lexicon=small, notes={k: notes[k] for k in small})
    lstm_small.model = lstm.model
    preds = run(lstm_small, items)
    g_n = det_any = det_exact = flagged = 0
    for it, pr in zip(items, preds):
        for s, e, sl, *_ in it["spans"]:
            if sl not in held or e > MAXLEN:
                continue
            g_n += 1
            ov = [f for f in pr["spans"] if f["start"] < e and f["end"] > s]
            det_any += bool(ov)
            det_exact += any(f["start"] == s and f["end"] == e for f in ov)
            flagged += any(not f["known"] for f in ov)
    if not full:
        say("")
        say(f"사전에 없는 신조어 감지 (학습·사전 모두에서 뺀 {len(held)}개 단어, {g_n}구간)")
        say(f"  신조어로 감지 {pct(det_any / g_n)}  (경계까지 정확 {pct(det_exact / g_n)})  → '사전에 없는 말'로 알림 {pct(flagged / g_n)}")

    # ── 표준 문장 오탐
    items = load("test_identity")
    texts = [it["text"] for it in items if not it["spans"]] + std_sents
    res = lstm.analyze(texts[:0]) if False else None
    n_fp = n_fp_base = 0
    for k in range(0, len(texts), 128):
        for t, r in zip(texts[k:k + 128], lstm.analyze(texts[k:k + 128])):
            n_fp += bool(r["spans"])
            n_fp_base += base.convert(t) != t
    say("")
    say(f"표준 문장 오탐 ({len(texts)}문장: 바꿀 말이 없는 문장을 건드린 비율)")
    say(f"  LSTM {pct(n_fp / len(texts))}   사전만(기존) {pct(n_fp_base / len(texts))}")

    name = "tagger_report_web.txt" if "--web" in sys.argv else "tagger_report.txt"
    if ckpt:
        name = "tagger_report_" + os.path.splitext(os.path.basename(ckpt))[0] + ".txt"
    with open(os.path.join(HERE, "results", name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
