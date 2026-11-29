"""실제 말투 문장이 부족한 신조어에 일상 말투 틀로 문장을 만든다 → data/frame_sentences.txt (학습 전용)

  - 실제 문장(mined_real)이 하나도 없는 단어: 6문장, 문장이 아예 없는 단어: 8문장, 나머지: 2문장
  - 사람을 가리키는 말 / 구절형(안물안궁, 킹받다 …) / 그 밖의 말로 나눠 어울리는 틀을 쓴다
  - 조사(이/가, 이야/야 …)는 단어 받침에 맞춘다. 정답 문장은 build_tagger_data.py 가 사전 표준어로 만든다.
    python data/gen_frame_sentences.py
"""
import collections
import csv
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "frame_sentences.txt")

PERSON_END = ("사람", "족", "생", "러", "아이", "남성", "여성", "노인", "학생", "엄마", "세대", "소비자", "무리",
              "직장인", "초보", "팬", "동물", "운전자")
G = ["반", "회사", "동아리", "단톡방", "팀", "과", "알바"]

PERSON = ["우리 {g}에 [w] 한 명 있어", "걔 완전 [w](야)", "나 진짜 [w]인가 봐", "[w]처럼 굴지 마",
          "그 사람 [w] 같아", "[w](랑) 같이 다니기 힘들어", "요즘 [w]들 많더라", "[w]한테 또 당했어",
          "내 친구가 딱 [w](야)", "솔직히 나도 [w](야)"]
THING = ["요즘 [w] 얘기 많이 하더라", "이거 완전 [w](네)", "친구가 [w](라고) 하더라", "[w] 진짜 공감돼",
         "너 [w] 알아?", "[w] 처음 들어 봐", "그거 [w] 아니야?", "[w](가) 요즘 유행이래", "단톡방에 [w] 얘기 나와서 웃었어",
         "[w] 때문에 한참 웃었어", "어제 [w] 얘기했잖아"]
PHRASE = ["아 [w]", "와 진짜 [w]", "솔직히 [w]", "그 말 듣고 [w]", "[w] ㅋㅋ", "오늘 [w]", "그냥 [w]", "야 [w]"]

PAIRS = {"가": ("이", "가"), "야": ("이야", "야"), "랑": ("이랑", "랑"), "네": ("이네", "네"),
         "라고": ("이라고", "라고"), "다": ("이다", "다")}


def batchim(ch):
    code = ord(ch) - 0xAC00
    if 0 <= code < 11172:
        return code % 28 != 0
    return ch.isdigit() and ch in "013678"


def render(frame, w):
    s = frame.replace("[w]", f"[{w}]")
    return re.sub(r"\]\((가|야|랑|네|라고|다)\)",
                  lambda m: "]" + PAIRS[m.group(1)][0 if batchim(w[-1]) else 1], s)


def main():
    rng = random.Random(5)
    lex = list(csv.DictReader(open(os.path.join(HERE, "lexicon.csv"), encoding="utf-8")))
    real, allc = collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(os.path.join(HERE, "parallel.csv"), encoding="utf-8")):
        for w in (r["slang"] or "").split("|"):
            if w:
                allc[w] += 1
                real[w] += r["origin"] == "mined_real"
    lines, stat = ["# gen_frame_sentences.py 가 만든 학습 전용 문장. 형식: 신조어|[ ]로 표시한 문장"], collections.Counter()
    hand = {l.split("|", 1)[0] for l in open(os.path.join(HERE, "note_sentences.txt"), encoding="utf-8")
            if "|" in l and not l.startswith("#")}   # 직접 쓴 예문이 있는 비하·주의 표현은 틀 문장을 만들지 않는다
    ctx = {r["word"] for r in csv.DictReader(open(os.path.join(HERE, "context_words.csv"), encoding="utf-8"))}
    for r in lex:
        w, std = r["slang"], r["standard"]
        if w in ctx or w in hand:
            continue
        n = 8 if allc[w] == 0 else (6 if real[w] == 0 else 2)
        if r["kind"] == "F" or std.endswith(("다", "요", "해", "쳐")):
            frames, cat = PHRASE, "phrase"
        elif std.endswith(PERSON_END) or std.endswith("이") and not std.endswith("일"):
            frames, cat = PERSON, "person"
        else:
            frames, cat = THING, "thing"
        for fr in rng.sample(frames, min(n, len(frames))):
            s = render(fr, w).replace("{g}", rng.choice(G))
            lines.append(f"{w}|{s}")
        stat[cat] += 1
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines) - 1, "문장", dict(stat))


if __name__ == "__main__":
    main()
