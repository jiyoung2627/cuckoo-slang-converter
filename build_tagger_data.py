"""LSTM 탐지 모델의 학습 데이터를 만든다.

한 문장마다 다음 라벨을 붙인다.
  - 글자별 태그 O / B / I  : 어디가 (바꿔야 할) 신조어인가   → 탐지 + 문맥 판단
  - 구간별 뜻 번호          : 뜻이 둘인 말(각, 딜, 힐)의 어느 뜻인가 → 뜻 선택
  - 구간별 일반/주의/비하    : 경고가 필요한 말인가              → 표현 분류

재료
  data/parallel.csv          기존 신조어 문장 ↔ 표준 문장 (원문과 정답을 비교해 구간을 찾는다)
  data/context_templates.txt 같은 단어가 신조어/원래 뜻으로 쓰인 예문 (직접 작성)
  data/context_templates_gen.txt  위 예문을 상황·대상 조합으로 늘린 것 (학습 전용, gen_context_examples.py)
  data/frame_sentences.txt  사전 단어를 일상 말투 틀에 넣은 문장 (학습 전용, gen_frame_sentences.py)
  data/note_sentences.txt   비하·주의 표현 예문 (직접 작성, 학습 전용)
  data/extra_sentences.txt  인식이 약했던 단어 예문 (직접 작성, 학습 전용: 싹싹김치·막나귀·줴줴·밤티·읽씹·손절 …)
  data/new_slang.txt        사전에 없는 신조어 예문 (gen_new_slang.py, 단어 단위로 학습/시험 분리)
  data/carriers.txt          평범한 문장 (예문 앞뒤에 붙여 문맥을 다양하게)

시험 세트를 정직하게 만들기 위해 일부 신조어는 학습에서 통째로 뺀다 (HOLD).
사용:  python build_tagger_data.py
"""
import csv
import json
import os
import random
import re
from collections import Counter

from tagger_common import (DATA, NOTE_ID, Converter, exact_scan, find_gold_spans,
                           load_context_words, load_lexicon, load_modifiers, load_verbs, replace_spans)

OUT = os.path.join(DATA, "tagger")
SEED = 7

# 처음 보는 비하/주의 표현도 알아보는지 보려고 학습에서 뺀다
HOLD_NOTE = {"급식충", "김치녀", "찌질이", "개저씨", "억빠", "을질"}
N_HOLD_GENERAL = 40

PREFIX = ["", "", "", "근데 ", "아 ", "솔직히 ", "어제 ", "야 ", "진짜 ", "그래서 ", "혹시 ", "오늘 ", "와 "]
SUFFIX = ["", "", "", " ㅋㅋ", " ㅠㅠ", "!", ".", "ㅋㅋㅋ", "~", "?!"]


def read_templates(path):
    groups = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            word, kind, sent = line.split("|", 2)
            groups.setdefault((word, kind), []).append(sent)
    return groups


def parse_marked(sent):
    """'그 대답 완전 [사이다]였어' -> ('그 대답 완전 사이다였어', [(6, 9)])"""
    text, spans = "", []
    for part in re.split(r"(\[[^\]]+\])", sent):
        if part.startswith("[") and part.endswith("]"):
            w = part[1:-1]
            spans.append((len(text), len(text) + len(w)))
            text += w
        else:
            text += part
    return text, spans


def wrap(text, spans, rng, carriers):
    pre, suf = rng.choice(PREFIX), rng.choice(SUFFIX)
    if rng.random() < 0.3:
        pre = rng.choice(carriers) + " " + pre
    if rng.random() < 0.2:
        suf = suf + " " + rng.choice(carriers)
    return pre + text + suf, [(s + len(pre), e + len(pre)) for s, e in spans]


def main():
    import sys
    FULL = "--full" in sys.argv   # 웹에 올릴 최종 모델용: 시험용으로 뗀 단어도 학습 문장에서는 쓴다
    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)
    lex, notes = load_lexicon(with_notes=True)
    ctx = load_context_words()
    mods = load_modifiers()
    verbs = load_verbs()
    conv = Converter(fuzzy=False)
    rows = list(csv.DictReader(open(os.path.join(DATA, "parallel.csv"), encoding="utf-8")))

    # ── 시험용으로 뺄 신조어
    train_slang = Counter(s for r in rows if r["split"] == "train" for s in r["slang"].split("|") if s)
    orig_unseen = {s for r in rows if r["split"] == "test_unseen" for s in r["slang"].split("|") if s}
    pool = sorted(s for s in train_slang
                  if not notes.get(s) and s not in ctx and len(s) >= 2 and train_slang[s] >= 8)
    hold_general = set(rng.sample(pool, N_HOLD_GENERAL))
    prev = os.path.join(OUT, "holdout.json")
    if os.path.exists(prev):                     # 이전과 같은 단어를 시험용으로 유지 (결과 비교를 위해)
        hold_general = set(json.load(open(prev, encoding="utf-8"))["hold_general"])
    hold_general &= set(lex)
    HOLD = HOLD_NOTE | hold_general | orig_unseen

    carriers = [l.strip() for l in open(os.path.join(DATA, "carriers.txt"), encoding="utf-8")
                if l.strip() and not any(w in l for w in ctx)]

    out = {}
    stat = Counter()

    def add(split, text, spans, tgt, origin, meta=None):
        out.setdefault(split, []).append(dict(text=text, spans=spans, tgt=tgt, origin=origin, meta=meta or {}))

    # ── 1) 기존 신조어 문장
    for r in rows:
        slangs = [s for s in r["slang"].split("|") if s]
        if any(s in ctx for s in slangs):
            stat["skip_context_word"] += 1
            continue
        src, tgt = r["src"], r["tgt"]
        identity = r["origin"].startswith("identity")
        if identity:
            gold = []
        else:
            gold = find_gold_spans(src, tgt, slangs)
            if gold is None:
                stat["span_fail"] += 1
                continue
            # 사전에서 뺀 말(사람 이름·표준어 등)은 '바꾸지 않는 말'로 둔다
            dropped = [g for g in gold if g[2] not in lex]
            if dropped:
                stat["dropped_not_slang"] += len(dropped)
                gold = [g for g in gold if g[2] in lex]
        # 보조 라벨: 사전 완전일치로 찾은 다른 신조어도 표시 (표준 문장에 섞여 있던 단톡방·팀플 등 포함)
        silver = [x for x in exact_scan(src, conv, skip=set(ctx))
                  if all(x[1] <= g[0] or x[0] >= g[1] for g in gold)]
        spans = [(s, e, sl, NOTE_ID[notes.get(sl, "")], 0) for s, e, sl in gold + silver]
        spans.sort()
        all_sl = {sp[2] for sp in spans}
        split = r["split"]
        if split == "dev_new":
            split = "dev"
        if all_sl & HOLD and not (FULL and split in ("train", "dev")):
            split = "test_unseen"
        stat["silver_spans"] += len(silver)
        if identity and silver:
            stat["identity_had_slang"] += 1
        # 정답 문장은 지금 사전의 표준어로 다시 만든다 (고친 표준어·보조 라벨 반영)
        tgt = replace_spans(src, [(s0, e0, lex[sl], mods.get(sl, ""), verbs.get(sl, "")) for s0, e0, sl in gold + silver])
        add(split, src, spans, tgt, r["origin"], {"variant": r["variant"]})

        # 표준어 쪽 문장도 "바꿀 말 없음" 예시로 (학습에만, 절반)
        if split == "train" and not identity and gold and rng.random() < 0.5:
            if not exact_scan(tgt, conv) and not any(w in tgt for w in ctx):
                add("train", tgt, [], tgt, "tgt_negative")

    # ── 2) 문맥 판단 예문
    groups = read_templates(os.path.join(DATA, "context_templates.txt"))
    extra = read_templates(os.path.join(DATA, "context_templates_extra.txt"))
    plan = []
    for (word, kind), sents in groups.items():
        n = len(sents)
        for k, sent in enumerate(sents):
            plan.append((word, kind, sent, "test_context" if k >= n - 2 else ("dev" if k == n - 3 else "train")))
    for (word, kind), sents in extra.items():
        plan += [(word, kind, sent, "train") for sent in sents]       # 추가 예문은 학습에만
    gen = read_templates(os.path.join(DATA, "context_templates_gen.txt"))
    for (word, kind), sents in gen.items():
        plan += [(word, kind, sent, "train_gen") for sent in sents]   # 조합으로 만든 예문도 학습에만
    for word, kind, sent, part in plan:
        if True:
            reps = {"train": 20, "train_gen": 3, "dev": 4, "test_context": 6}[part]
            part = "train" if part == "train_gen" else part
            text0, marks = parse_marked(sent)
            for _ in range(reps):
                text, ms = wrap(text0, marks, rng, carriers)
                if kind == "L":
                    spans, tgt = [], text
                else:
                    sense = int(kind)
                    _, std, note, mod, verb = ctx[word][sense]
                    spans = [(s, e, word, NOTE_ID[note], sense) for s, e in ms]
                    tgt = replace_spans(text, [(s, e, std, mod, verb) for s, e in ms])
                add(part, text, spans, tgt, "context", {"word": word, "kind": kind})

    # ── 2-2) 실제 말투 틀로 만든 문장 (data/frame_sentences.txt, 학습에만)
    n_frame = 0
    frame_lines = []
    for fn in ("frame_sentences.txt", "note_sentences.txt", "extra_sentences.txt"):
        frame_lines += list(open(os.path.join(DATA, fn), encoding="utf-8")) * (1 if fn == "frame_sentences.txt" else 2)
    for line in frame_lines:
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        word, sent = line.split("|", 1)
        if word not in lex or (word in HOLD and not FULL):
            continue
        text0, marks = parse_marked(sent)
        for _ in range(2):
            text, ms = wrap(text0, marks, rng, carriers)
            gold = [(a, b, word) for a, b in ms]
            silver = [x for x in exact_scan(text, conv, skip=set(ctx))
                      if all(x[1] <= g[0] or x[0] >= g[1] for g in gold)]
            if any(x[2] in HOLD for x in silver) and not FULL:
                continue
            both = sorted(gold + silver)
            spans = [(a, b, sl, NOTE_ID[notes.get(sl, "")], 0) for a, b, sl in both]
            tgt = replace_spans(text, [(a, b, lex[sl], mods.get(sl, ""), verbs.get(sl, "")) for a, b, sl in both])
            add("train", text, spans, tgt, "frame")
            n_frame += 1
    stat["frame"] = n_frame

    # ── 2-3) 사전에 없는 신조어 예문 (data/new_slang.txt). 신조어 자리라고 표시하되 정답 문장은 그대로 둔다
    n_new = Counter()
    for line in open(os.path.join(DATA, "new_slang.txt"), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        word, part, note, sent = line.split("|", 3)
        text0, marks = parse_marked(sent)
        split = "train" if part == "train" else "test_newslang"
        for _ in range(2 if split == "train" else 1):
            text, ms = wrap(text0, marks, rng, carriers)
            gold = [(a, b, word) for a, b in ms]
            silver = [x for x in exact_scan(text, conv, skip=set(ctx))
                      if all(x[1] <= g[0] or x[0] >= g[1] for g in gold)]
            spans = [(a, b, word, NOTE_ID[note], 0) for a, b in ms] + \
                    [(a, b, sl, NOTE_ID[notes.get(sl, "")], 0) for a, b, sl in silver]
            tgt = replace_spans(text, [(a, b, lex[sl], mods.get(sl, ""), verbs.get(sl, "")) for a, b, sl in silver])
            add(split, text, sorted(spans), tgt, "newslang", {"word": word})
            n_new[split] += 1
    stat["newslang"] = dict(n_new)

    # ── 3) 학습 데이터 늘리기 (학습 세트에만)
    train_rows = [x for x in out["train"] if x["origin"] not in ("context", "tgt_negative", "newslang")]
    swap_pool = sorted(w for w in lex if (FULL or w not in HOLD) and w not in ctx and len(w) >= 2)
    n_swap = n_cat = 0
    for x in list(train_rows):
        if not x["spans"] or rng.random() > 0.5:
            continue
        # 신조어 바꿔 끼우기: 문장 틀과 단어를 따로 배우게 한다
        text, new_spans, shift = x["text"], [], 0
        for s0, e0, sl, note, sense in sorted(x["spans"]):
            w = rng.choice(swap_pool)
            s1, e1 = s0 + shift, e0 + shift
            text = text[:s1] + w + text[e1:]
            new_spans.append((s1, s1 + len(w), w, NOTE_ID[notes.get(w, "")], 0))
            shift += len(w) - (e0 - s0)
        add("train", text, new_spans, None, "aug_swap")
        n_swap += 1
    for _ in range(4000):
        # 문장 이어 붙이기: 한 문장에 신조어가 여러 개, 여러 위치에 나오게
        a, b = rng.choice(train_rows), rng.choice(train_rows)
        off = len(a["text"]) + 1
        add("train", a["text"] + " " + b["text"],
            list(a["spans"]) + [(s0 + off, e0 + off, *rest) for s0, e0, *rest in b["spans"]],
            None, "aug_concat")
        n_cat += 1
    stat["aug_swap"], stat["aug_concat"] = n_swap, n_cat

    # ── 저장
    for split, items in out.items():
        rng.shuffle(items)
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump({"hold_note": sorted(HOLD_NOTE), "hold_general": sorted(hold_general),
               "orig_unseen": sorted(orig_unseen)},
              open(os.path.join(OUT, "holdout.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("분할별 문장 수:")
    for k in sorted(out):
        n_sp = sum(len(x["spans"]) for x in out[k])
        print(f"  {k:14s} {len(out[k]):6d}문장  신조어 구간 {n_sp}")
    print("기타:", dict(stat))
    print("학습에서 뺀 신조어:", len(HOLD), "개 (비하·주의", len(HOLD_NOTE), "+ 일반", len(hold_general),
          "+ 원래 시험용", len(orig_unseen), ")")


if __name__ == "__main__":
    main()
