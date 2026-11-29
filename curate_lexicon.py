"""사전을 '안전한 항목'과 '중의적인 항목'으로 자동 분리한다.

문제
----
사전을 키우면 재현율은 오르지만 오탐이 같이 는다. 신조어 중 상당수가
표준어로도 쓰이기 때문이다.

    전공, 교양, 숙소, 인턴, 연차   -> 애초에 표준어
    감성, 신상, 각, 딜, 힐         -> 표준어로도 쓰이고 신조어로도 쓰임 (중의적)
    캐리, 트롤, 라떼               -> 맥락에 따라 다름

판별 방법
--------
표준어 문장 말뭉치에서 그 말이 '표준어로' 몇 번 쓰였는지 센다.
자주 쓰였다면 그건 변환 대상이 아니다. 문맥을 봐야 하는 말이다.

    threshold 번 이상 등장  ->  data/ambiguous.csv 로 분리 (변환하지 않음)
    그 미만                 ->  data/lexicon.csv 에 남김 (변환함)

분리된 항목은 버리는 게 아니다. 문맥을 보고 판단해야 하므로 모델이 필요한 자리다.

    python curate_lexicon.py --real_csv <표준어문장csv>
"""
import argparse, csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_csv", default=None)
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--known_slang_csv", default=None,
                    help="신조어임이 확실한 목록(title 컬럼). 이 목록에 있으면 중의적으로 판정하지 않는다")
    ap.add_argument("--apply", action="store_true", help="파일을 실제로 나눠 쓴다")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "lexicon.csv"), encoding="utf-8")))
    amb_path = os.path.join(HERE, "data", "ambiguous.csv")
    if os.path.exists(amb_path):
        rows += list(csv.DictReader(open(amb_path, encoding="utf-8")))

    sents = []
    if a.real_csv and os.path.exists(a.real_csv):
        import pandas as pd
        df = pd.read_csv(a.real_csv)
        for c in ("normal_question", "normal_answer"):
            if c in df.columns:
                sents += [t for t in df[c] if isinstance(t, str)]
    with open(os.path.join(HERE, "data", "carriers.txt"), encoding="utf-8") as f:
        sents += [l.strip() for l in f if l.strip()]
    blob = "\n".join(sents)
    known = set()
    if a.known_slang_csv and os.path.exists(a.known_slang_csv):
        import pandas as pd
        kdf = pd.read_csv(a.known_slang_csv, usecols=["title"])
        known = {str(t).strip() for t in kdf["title"] if isinstance(t, str)}
    print(f"표준어 문장 {len(sents):,}개로 검사합니다. 사전 항목 {len(rows)}개.")
    if known:
        print(f"신조어임이 확실한 목록 {len(known)}개는 중의 판정에서 제외합니다.")

    safe, amb = [], []
    for r in rows:
        w = r["slang"]
        # 어절 경계에서 그 말이 그대로 쓰인 횟수
        pat = re.compile(r"(?<![가-힣A-Za-z0-9])" + re.escape(w) + r"(?![가-힣])")
        n = len(pat.findall(blob))
        r = dict(r)
        r["standard_hits"] = n
        # 말뭉치가 완전한 표준어가 아니라 신조어가 남아 있다.
        # 신조어임이 확실한 말은 빈도가 높아도 중의적으로 보지 않는다.
        (amb if (n >= a.threshold and w not in known) else safe).append(r)

    amb.sort(key=lambda r: -r["standard_hits"])
    print(f"\n안전 {len(safe)}개 / 중의적 {len(amb)}개 (기준: 표준어 문장에 {a.threshold}회 이상)")
    print("\n중의적으로 판정된 항목 (상위 25)")
    for r in amb[:25]:
        print(f"  {r['slang']:12s} {r['standard_hits']:4d}회   {r['standard']}")

    if a.apply:
        with open(os.path.join(HERE, "data", "lexicon.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["slang", "standard", "kind", "note"])
            w.writeheader()
            for r in safe:
                w.writerow({k: r.get(k, "") for k in ("slang", "standard", "kind", "note")})
        with open(amb_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["slang", "standard", "kind", "note", "standard_hits"])
            w.writeheader()
            for r in amb:
                w.writerow({k: r.get(k, "") for k in ("slang", "standard", "kind", "note", "standard_hits")})
        print(f"\n저장: data/lexicon.csv ({len(safe)}개), data/ambiguous.csv ({len(amb)}개)")
    else:
        print("\n(--apply 를 붙이면 실제로 파일을 나눕니다)")


if __name__ == "__main__":
    main()
