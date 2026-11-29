"""웹 데모. 파이썬 표준 라이브러리만 사용 (Flask 등 설치 불필요).

    python serve.py                 # http://127.0.0.1:8000
    python serve.py --port 8080

/convert 에 POST(JSON: {"text": "...", "mode": "lstm"}) 하면 변환 결과를 돌려준다.
(화면은 tagger.js 로 브라우저 안에서 같은 LSTM을 직접 돌리므로 서버 없이도 동작한다)
프론트엔드를 따로 만들 때도 이 엔드포인트를 그대로 쓸 수 있다.
"""
import argparse, json, mimetypes, os, posixpath, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import Pipeline  # noqa: E402

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>신조어 변환기</title>
<style>
  :root { --bg:#faf9f7; --fg:#1c1b1a; --mut:#6b6967; --line:#e2dfda; --card:#fff;
          --accent:#2e6f5e; --accent-soft:#e4efe9; --warn:#b06a3b; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
    --bg:#191817; --fg:#f2f0ed; --mut:#a3a09c; --line:#343230; --card:#222120;
    --accent:#7fc9b2; --accent-soft:#24352f; --warn:#d99c6a; } }
  * { box-sizing:border-box }
  body { margin:0; background:var(--bg); color:var(--fg); padding:48px 16px;
         font-family:-apple-system,BlinkMacSystemFont,"Pretendard","Apple SD Gothic Neo",sans-serif;
         display:flex; justify-content:center; }
  main { width:100%; max-width:720px }
  h1 { font-size:1.45rem; margin:0 0 6px; letter-spacing:-.02em }
  p.sub { margin:0 0 26px; color:var(--mut); font-size:.9rem; line-height:1.6 }
  textarea { width:100%; min-height:104px; padding:14px; font-size:1rem; line-height:1.6;
             font-family:inherit; background:var(--card); color:var(--fg);
             border:1px solid var(--line); border-radius:10px; resize:vertical }
  .ex { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px }
  .ex button { background:transparent; color:var(--mut); border:1px solid var(--line);
               font-size:.85rem; padding:6px 11px; border-radius:7px; cursor:pointer; font:inherit;
               font-size:.85rem }
  .row { display:flex; gap:10px; align-items:center; margin:16px 0 }
  select,button.go { font:inherit; padding:9px 14px; border-radius:8px;
                     border:1px solid var(--line); background:var(--card); color:var(--fg) }
  button.go { background:var(--accent); color:#fff; border:none; font-weight:600; cursor:pointer }
  button.go:disabled { opacity:.5; cursor:default }
  .lbl { font-size:.78rem; color:var(--mut); text-transform:uppercase;
         letter-spacing:.06em; margin:18px 0 6px }
  .out { padding:16px; background:var(--card); border:1px solid var(--line);
         border-radius:10px; font-size:1.05rem; line-height:1.75; min-height:58px; white-space:pre-wrap }
  .out mark { background:var(--accent-soft); color:inherit; padding:1px 3px; border-radius:4px;
              font-weight:600 }
  .meta { margin-top:10px; font-size:.84rem; color:var(--mut); line-height:1.7 }
  .tag { display:inline-block; padding:2px 8px; border-radius:999px; font-size:.76rem;
         border:1px solid var(--line); margin-right:6px }
  .tag.dict { border-color:var(--accent); color:var(--accent) }
  .tag.model { border-color:var(--warn); color:var(--warn) }
  .caution { margin-top:12px; padding:11px 14px; border-radius:9px; font-size:.88rem; line-height:1.6;
             border:1px solid var(--warn); color:var(--warn); background:transparent }
  .caution b { font-weight:600 }
</style></head><body><main>
  <h1>한국어 신조어 변환기</h1>
  <p class="sub">신조어가 섞인 문장을 표준어로 바꿉니다. 말투와 이모티콘은 그대로 둡니다.<br>
     사전이 먼저 찾고, 사전이 못 찾은 문장만 신경망이 처리합니다.</p>
  <textarea id="t" placeholder="예) 오운완 인증합니다ㅋㅋ"></textarea>
  <div class="ex">
    <button data-ex="오운완 인증합니다ㅋㅋ">기본</button>
    <button data-ex="점메 추 좀 해줘">띄어쓰기 변이</button>
    <button data-ex="만렙렙렙 찍었다">글자 반복</button>
    <button data-ex="갓생이랑 워라밸 둘 다 챙기고 싶어">신조어 2개</button>
    <button data-ex="내일 아침 회의가 한 시간 늦춰졌대요">바꿀 게 없는 문장</button>
    <button data-ex="댓글에 맘충이라고 적혀 있었어">비하 표현 경고</button>
  </div>
  <div class="row">
    <select id="m">
      <option value="hybrid">hybrid (사전 → 신경망)</option>
      <option value="dict">dict (사전만)</option>
      <option value="model">model (신경망만)</option>
    </select>
    <button class="go" id="go">변환</button>
  </div>
  <div class="lbl">결과</div>
  <div class="out" id="o"></div>
  <div class="meta" id="meta"></div>
  <div id="caution"></div>
<script>
const t=document.getElementById('t'),o=document.getElementById('o'),
      go=document.getElementById('go'),m=document.getElementById('m'),meta=document.getElementById('meta'),
      caution=document.getElementById('caution');
document.querySelectorAll('.ex button').forEach(b=>b.onclick=()=>{t.value=b.dataset.ex;convert()});
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function convert(){
  const text=t.value.trim(); if(!text){o.textContent='';meta.textContent='';return}
  go.disabled=true; o.textContent='변환 중...'; meta.textContent=''; caution.innerHTML='';
  try{
    const r=await fetch('/convert',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text,mode:m.value})});
    const j=await r.json();
    if(j.error){o.textContent='오류: '+j.error; meta.textContent=''; caution.innerHTML=''; }
    else{
      let html=esc(j.result);
      (j.hits||[]).forEach(h=>{ html=html.replace(esc(h.standard), '<mark>'+esc(h.standard)+'</mark>'); });
      o.innerHTML=html;
      const names={dict:'사전',model:'신경망',none:'변환 없음'};
      let mt='<span class="tag '+j.source+'">'+names[j.source]+'</span>';
      if(j.hits&&j.hits.length) mt+=j.hits.map(h=>h.stem+' → '+h.standard+
        (h.how==='fuzzy'?' <em>(철자 변이)</em>':'')).join(' · ');
      else if(j.source==='none') mt+='사전에 없는 신조어이거나, 바꿀 것이 없는 문장입니다.';
      else if(j.source==='model') mt+='사전이 찾지 못해 신경망이 생성했습니다. 정확도가 낮을 수 있습니다.';
      meta.innerHTML=mt;
      const warn=(j.hits||[]).filter(h=>h.note==='비하'||h.note==='주의');
      caution.innerHTML=warn.map(h=>'<div class="caution">※ <b>'+esc(h.slang)+'</b>'+
        (h.note==='비하'
          ? '은(는) 사람을 깎아내리는 표현입니다. 뜻은 보여 드리지만, 쓰지 않는 편이 좋습니다.'
          : '은(는) 상대가 불쾌하게 느낄 수 있는 표현입니다.')+'</div>').join('');
    }
  }catch(e){ o.textContent='오류: '+e.message }
  go.disabled=false;
}
go.onclick=convert;
t.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='Enter')convert()});
</script></main></body></html>"""


def _find_web():
    """index.html 이 들어 있는 화면 폴더를 찾는다.

    폴더 이름이 바뀌어도(web -> cuckoo-web 처럼) 코드를 고칠 필요가 없게,
    아래 이름을 차례로 보고 없으면 바로 아래 폴더를 한 겹만 훑는다.
    환경변수 CUCKOO_WEB 로 직접 지정할 수도 있다.
    """
    env = os.environ.get("CUCKOO_WEB")
    if env and os.path.isfile(os.path.join(env, "index.html")):
        return os.path.abspath(env)
    for name in ("cuckoo-web", "web", "public", "static", "frontend"):
        d = os.path.join(HERE, name)
        if os.path.isfile(os.path.join(d, "index.html")):
            return d
    try:
        for name in sorted(os.listdir(HERE)):
            d = os.path.join(HERE, name)
            if (not name.startswith((".", "__")) and os.path.isdir(d)
                    and os.path.isfile(os.path.join(d, "index.html"))):
                return d
    except OSError:
        pass
    return None


WEB = _find_web()


def make_handler(pipes):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            # web/ 폴더가 있으면 그쪽 화면을 쓴다. 없으면 내장 화면으로 떨어진다.
            rel = posixpath.normpath(self.path.split("?")[0]).lstrip("/")
            if rel in ("", "."):
                rel = "index.html"
            if WEB and ".." not in rel.split("/"):
                full = os.path.join(WEB, rel)
                if os.path.isfile(full):
                    ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                    if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
                        ctype += "; charset=utf-8"
                    with open(full, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            if rel in ("index.html",):
                self._send(200, PAGE, "text/html; charset=utf-8")
            else:
                self._send(404, "not found", "text/plain; charset=utf-8")

        def do_POST(self):
            if self.path != "/convert":
                return self._send(404, '{"error":"not found"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                text = str(req.get("text", ""))[:500]
                mode = req.get("mode", "lstm")
                if mode not in pipes:
                    raise ValueError("mode는 " + "/".join(pipes) + " 중 하나여야 합니다")
                r = pipes[mode].convert(text)
                payload = dict(result=r["result"], source=r["source"],
                               hits=[dict(stem=h["stem"], slang=h["slang"],
                                          standard=h["standard"], how=h["how"],
                                          note=h.get("note", ""),
                                          confidence=h.get("confidence")) for h in r["hits"]],
                               unknown=r.get("unknown", []), density=r.get("density"))
                self._send(200, json.dumps(payload, ensure_ascii=False),
                           "application/json; charset=utf-8")
            except Exception as e:
                self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False),
                           "application/json; charset=utf-8")

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="copy_bi")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print("준비 중...")
    pipes = {}
    try:
        pipes["lstm"] = Pipeline("lstm")
    except Exception as e:                         # 체크포인트가 없으면 이전 방식만
        print(f"[안내] LSTM 모델을 불러오지 못했습니다 ({e})")
    hybrid = Pipeline("hybrid", a.kind)
    pipes["hybrid"] = hybrid
    # 세 모드가 같은 객체를 공유해 메모리와 로딩 시간을 아낀다
    d = Pipeline.__new__(Pipeline)
    d.mode, d.dict_conv, d.model = "dict", hybrid.dict_conv, None
    pipes["dict"] = d
    mo = Pipeline.__new__(Pipeline)
    mo.mode, mo.dict_conv, mo.model = "model", None, hybrid.model
    if hybrid.model is not None:
        mo.vocab, mo.reverse, mo._translate = hybrid.vocab, hybrid.reverse, hybrid._translate
    pipes["model"] = mo
    print(f"사전 {len(hybrid.dict_conv.lex)}개 · LSTM {'사용' if 'lstm' in pipes else '없음'}"
          f" · 화면 {os.path.basename(WEB) + '/' if WEB else '내장'}")
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(pipes))
    print(f"http://{a.host}:{a.port}   (Ctrl+C 로 종료)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료")


if __name__ == "__main__":
    main()
