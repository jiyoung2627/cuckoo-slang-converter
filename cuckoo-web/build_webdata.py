"""data/lexicon.csv 로 web/data.js 를 만든다. 사전을 고친 뒤 한 번 돌리면 된다.

    python build_webdata.py
"""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "lexicon.csv"), encoding="utf-8")))
    amb_path = os.path.join(ROOT, "data", "ambiguous.csv")
    amb = list(csv.DictReader(open(amb_path, encoding="utf-8"))) if os.path.exists(amb_path) else []
    words = {}
    for r in rows:
        note = (r.get("note") or "").strip()
        mod = (r.get("modifier") or "").strip()      # 꾸밈 형태 ('장원영 케이크' → '아주 예쁜 케이크')
        verb = (r.get("verb") or "").strip()     # 동사 형태 ('손절했어' → '관계를 정리했어')
        if verb:
            words[r["slang"]] = [r["standard"], note, mod, verb]
        elif mod:
            words[r["slang"]] = [r["standard"], note, mod]
        else:
            words[r["slang"]] = [r["standard"], note] if note else r["standard"]
    out = {"words": words, "ambiguous": {r["slang"]: r["standard"] for r in amb}}
    js = ("// data.js — 사전 데이터. 직접 고치지 말고 build_webdata.py 를 다시 돌리세요.\n"
          "window.CUCKOO_DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    path = os.path.join(HERE, "data.js")
    open(path, "w", encoding="utf-8").write(js)
    print(f"신조어 {len(words)}개 · 중의적 {len(amb)}개 -> {path} ({len(js)//1024}KB)")


if __name__ == "__main__":
    main()
