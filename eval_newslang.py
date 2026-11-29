"""사전에 없는 신조어(신신조어)를 알아채는지 확인한다.  python eval_newslang.py [--ckpt ...]
test_newslang: 학습에 한 번도 안 나온 신조어 25개가 든 문장 150개
test_identity: 바꿀 말이 없는 평범한 문장 300개 (여기서 '사전에 없는 신조어'라고 잘못 알리면 오탐)"""
import argparse
import json
import os

from lstm_pipeline import LSTMConverter

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    return [json.loads(l) for l in open(os.path.join(HERE, "data", "tagger", f"{name}.jsonl"), encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    c = LSTMConverter(ckpt=a.ckpt) if a.ckpt else LSTMConverter()
    items = load("test_newslang")
    hit = changed = 0
    per = {}
    for it in items:
        r = c.analyze(it["text"])
        w = it["meta"]["word"]
        s0 = it["text"].find(w)
        ok = any(not f["known"] and f["start"] <= s0 < f["end"] for f in r["spans"])
        hit += ok
        changed += r["result"] != it["text"] and it["tgt"] == it["text"]
        per.setdefault(w, [0, 0])
        per[w][0] += ok
        per[w][1] += 1
    ident = load("test_identity")
    fp = sum(any(not f["known"] for f in c.analyze(it["text"])["spans"]) for it in ident)
    print(f"처음 보는 신조어 알아챔  {hit}/{len(items)} ({100 * hit / len(items):.1f}%)")
    print(f"단어별: " + "  ".join(f"{w} {a}/{b}" for w, (a, b) in sorted(per.items())))
    print(f"평범한 문장을 '사전에 없는 신조어'로 잘못 알림  {fp}/{len(ident)} ({100 * fp / len(ident):.1f}%)")


if __name__ == "__main__":
    main()
