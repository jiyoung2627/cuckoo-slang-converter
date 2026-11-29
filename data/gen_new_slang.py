"""사전에 없는 신조어("신신조어") 예문을 만든다 → data/new_slang.txt

실제 신조어가 만들어지는 방식(-린이, -세권, -잼, -러, -충, 앞글자 줄임말, 킹-/갓- 붙이기)으로
사전에 없는 말을 만들고, 그 말이 들어간 문장에 "신조어 자리"라고 표시한다. 정답 문장은 바꾸지 않는다
(사전에 없으니 바꿀 수 없고, 알려 주기만 한다). 모델이 사전 힌트 없이도 신조어 모양을 알아보게 하려는 것이다.

단어 단위로 70%는 학습, 30%는 시험(test_newslang)으로 나눈다. 시험 단어는 학습에 한 번도 나오지 않는다.
    python data/gen_new_slang.py
"""
import csv
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "new_slang.txt")

WORDS = {
    # 무엇을 막 시작한 사람
    "beginner": ["러린이", "클린이", "베린이", "뜨린이", "서린이", "보린이", "와린이", "볼린이", "필린이", "낚린이",
                 "피린이", "커린이", "탁린이", "배린이", "스린이", "독린이", "춤린이", "겜린이"],
    # 가까이 있는 동네
    "near": ["붕세권", "떡세권", "다세권", "올세권", "숲세권", "학세권", "병세권", "공세권", "빵세권", "쿠세권", "카세권",
             "치세권", "국세권", "약세권"],
    # 하는 재미
    "fun": ["공잼", "겜잼", "먹잼", "덕잼", "쇼잼", "산잼", "퇴잼", "꾸잼", "집잼", "떡잼"],
    # 그걸 잘하는/자주 하는 사람
    "doer": ["말잘러", "글잘러", "겜잘러", "요잘러", "칼퇴러", "지각러", "밤샘러", "노잘러", "계획러", "약속러",
             "운잘러", "춤잘러"],
    # 깎아내리는 말 (-충)
    "insult": ["수시충", "지각충", "민폐충", "카공충", "관심충", "자랑충", "훈수충", "노답충"],
    # 앞글자 줄임말
    "abbr": ["퇴바집", "점먹산", "퇴후맥", "출전커", "시끝놀", "금퇴신", "주말순삭", "밤새공", "일끝맥", "아점먹",
             "주출근", "월퇴각", "야먹금", "점추부", "카공각"],
    # 킹·갓·핵 붙이기
    "prefix": ["킹귀", "킹멋", "킹예", "갓띵곡", "핵귀", "핵존멋", "킹받힘", "갓벽템", "킹성비", "핵꿀템"],
}

FRAMES = {
    "beginner": ["나 요즘 [w](야)", "[w](라서) 아직 서툴러", "[w]한테 추천해 줄 거 있어?", "우리 [w]들 모여라",
                 "[w] 탈출하고 싶다", "완전 [w]인데 잘 부탁해"],
    "near": ["우리 집 완전 [w](야)", "[w] 사는 게 꿈이야", "여기 [w](라서) 좋아", "이사 갈 때 [w]인지 봐",
             "[w] 최고다", "회사 근처가 [w](야)"],
    "fun": ["요즘 [w] 들렸어", "[w] 미쳤다", "주말엔 [w](지)", "[w]에 빠졌어", "이게 바로 [w](야)", "오늘 [w] 좀 봤어"],
    "doer": ["걔 완전 [w](야)", "나 [w](라서) 그래", "우리 팀 [w] 누구야?", "[w]들은 다르더라", "[w] 인정",
             "역시 [w](야)"],
    "insult": ["[w]들 때문에 짜증 나", "댓글에 [w]이라고 쓰여 있더라", "걔 완전 [w](야)", "[w] 소리 듣기 싫어",
               "[w]처럼 굴지 마", "단톡방에 [w] 또 나왔어"],
    "abbr": ["오늘은 [w](다)", "[w] 각이야", "[w] 콜?", "우리 [w] 하자", "[w] 어때", "나 지금 [w] 중"],
    "prefix": ["이거 완전 [w](다)", "[w] 인정", "와 [w]", "진짜 [w](네)", "[w] 그 자체", "오늘 옷 [w]"],
}
PAIRS = {"야": ("이야", "야"), "라서": ("이라서", "라서"), "지": ("이지", "지"), "다": ("이다", "다"), "네": ("이네", "네")}


def batchim(ch):
    code = ord(ch) - 0xAC00
    return 0 <= code < 11172 and code % 28 != 0


def render(fr, w):
    import re
    s = fr.replace("[w]", f"[{w}]")
    return re.sub(r"\]\((야|라서|지|다|네)\)", lambda m: "]" + PAIRS[m.group(1)][0 if batchim(w[-1]) else 1], s)


def main():
    rng = random.Random(23)
    lex = {r["slang"] for r in csv.DictReader(open(os.path.join(HERE, "lexicon.csv"), encoding="utf-8"))}
    ctx = {r["word"] for r in csv.DictReader(open(os.path.join(HERE, "context_words.csv"), encoding="utf-8"))}
    common = {l.strip() for l in open(os.path.join(HERE, "common_words.txt"), encoding="utf-8")}
    lines = ["# gen_new_slang.py 가 만든 사전에 없는 신조어 예문. 형식: 단어|train/test|표현 종류|문장"]
    n = {"train": 0, "test": 0}
    for cat, ws in WORDS.items():
        ws = [w for w in ws if w not in lex and w not in ctx and w not in common]
        rng.shuffle(ws)
        k = max(1, round(len(ws) * 0.3))
        for i, w in enumerate(ws):
            part = "test" if i < k else "train"
            note = "비하" if cat == "insult" else ""
            for fr in FRAMES[cat]:
                lines.append(f"{w}|{part}|{note}|{render(fr, w)}")
            n[part] += 1
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("학습 단어", n["train"], "시험 단어", n["test"], "문장", len(lines) - 1)


if __name__ == "__main__":
    main()
