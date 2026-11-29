/* 뻐꾸기 — 화면 동작.
 *
 * 변환은 두 경로로 이뤄집니다.
 *   1) serve.py 가 떠 있으면  POST /convert  (사전 + 신경망)
 *   2) 서버가 없으면          브라우저 안에서 data.js 사전으로 직접 처리
 * 두 경로 모두 "신조어 구간만 바꾸고 나머지 글자는 건드리지 않는다"는 규칙을 지킵니다.
 */
(function () {
  "use strict";

  var D = window.CUCKOO_DATA || { words: {}, ambiguous: {} };
  var $ = function (id) { return document.getElementById(id); };
  var input = $("input"), out = $("output"), go = $("go"), count = $("count"),
      mode = $("mode"), chips = $("chips"), words = $("words"),
      notes = $("notes"), answer = $("answer"), copyBtn = $("copy"),
      shuffleBtn = $("shuffle"), modeNew = $("mode-new");

  /* ── 한글 ──────────────────────────────── */
  var CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
  var JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";
  var JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";

  function hasBatchim(ch) {
    var c = ch.charCodeAt(0) - 0xac00;
    return c >= 0 && c < 11172 && c % 28 !== 0;
  }
  function isRieul(ch) {
    var c = ch.charCodeAt(0) - 0xac00;
    return c >= 0 && c < 11172 && c % 28 === 8;
  }
  /* 받침 유무에 따라 조사를 고른다 */
  var PAIRS = {
    "이": "이/가", "가": "이/가", "을": "을/를", "를": "을/를",
    "은": "은/는", "는": "은/는", "과": "과/와", "와": "과/와",
    "으로": "으로/로", "로": "으로/로", "이랑": "이랑/랑", "랑": "이랑/랑",
    "이라": "이라/라", "라": "이라/라", "이야": "이야/야", "야": "이야/야",
    "이란": "이란/란", "란": "이란/란",
    "이라고": "이라고/라고", "라고": "이라고/라고",
    "이라는": "이라는/라는", "라는": "이라는/라는",
    "이에요": "이에요/예요", "예요": "이에요/예요",
    "이잖아": "이잖아/잖아", "잖아": "이잖아/잖아",
    "이라서": "이라서/라서", "라서": "이라서/라서",
    "이라며": "이라며/라며", "라며": "이라며/라며",
    "이다": "이다/다", "다": "이다/다",
    /* 서술격 조사 '이다'의 활용형. 표제어도 표준어도 명사(구)라서
       받침 규칙만 지키면 그대로 이어 붙여도 문장이 성립한다.
       ('했어/하게' 같은 용언 활용형은 넣지 않는다. 명사구에 붙으면 비문이 된다) */
    "이었어": "이었어/였어", "였어": "이었어/였어",
    "이었어요": "이었어요/였어요", "였어요": "이었어요/였어요",
    "이었다": "이었다/였다", "였다": "이었다/였다",
    "이었는데": "이었는데/였는데", "였는데": "이었는데/였는데",
    "이었대": "이었대/였대", "였대": "이었대/였대",
    "이었지": "이었지/였지", "였지": "이었지/였지",
    "이었습니다": "이었습니다/였습니다", "였습니다": "이었습니다/였습니다",
    "이네": "이네/네", "네": "이네/네",
    "이지": "이지/지", "지": "이지/지",
    "이니까": "이니까/니까", "니까": "이니까/니까",
    "이거든": "이거든/거든", "거든": "이거든/거든",
    "이래": "이래/래", "래": "이래/래",
    "이구나": "이구나/구나", "구나": "이구나/구나",
    "이나": "이나/나", "나": "이나/나"
  };
  var FIXED = ["도", "만", "의", "에서", "에게", "에", "한테", "까지", "부터",
               "보다", "처럼", "마다", "밖에", "조차", "마저", "든지", "대로",
               "같이", "뿐", "하고",
               "인데", "입니다", "이기도", "이자", "이라면",
               "들", "들이", "들은", "들을", "들도", "들의", "들과", "들이랑", "들한테", "들에게", "들끼리", "들만", "들이야"];
  var JOSA = Object.keys(PAIRS).concat(FIXED)
    .sort(function (a, b) { return b.length - a.length; }).concat([""]);
  /* 1글자 표제어('각','썸','짤')는 아무 조사나 붙이면 표준어 단어와 겹친다.
     ('각' + '도' = 각도) 그래서 격조사·서술격 조사까지만 허용한다. */
  var MONO_OK = {};
  Object.keys(PAIRS).concat(["인데", "입니다", "이기도", "이자", "이라면", ""])
    .forEach(function (j) { MONO_OK[j] = true; });

  function pickJosa(word, pair) {
    var p = pair.split("/"), ch = word.charAt(word.length - 1);
    if (p[0].indexOf("으로") === 0) {
      return (hasBatchim(ch) && !isRieul(ch)) ? p[0] : p[1];
    }
    return hasBatchim(ch) ? p[0] : p[1];
  }

  /* 같은 글자가 이어지면 하나로 (만렙렙렙 → 만렙) */
  function collapse(s) {
    var o = "";
    for (var i = 0; i < s.length; i++) if (s.charAt(i) !== o.charAt(o.length - 1)) o += s.charAt(i);
    return o;
  }
  /* 자모로 분해. 점·가운뎃점은 버린다 (오.운완 → 오운완) */
  function toJamo(s) {
    var o = "";
    for (var i = 0; i < s.length; i++) {
      var ch = s.charAt(i), c = ch.charCodeAt(0) - 0xac00;
      if (c >= 0 && c < 11172) {
        o += CHO.charAt(Math.floor(c / 588)) + JUNG.charAt(Math.floor((c % 588) / 28));
        if (JONG.charAt(c % 28) !== " ") o += JONG.charAt(c % 28);
      } else if (ch.trim() && ".-_·".indexOf(ch) < 0) o += ch;
    }
    return o;
  }
  function key(s) { return toJamo(collapse(s)); }

  /* ── 사전 ──────────────────────────────── */
  var TABLE = {};
  var NOTE = {};
  var MOD = {};                     /* 꾸밈 형태: 뒤에 명사가 오면 이걸로 ('장원영 케이크' → '아주 예쁜 케이크') */
  var VERB = {};                    /* 동사 형태: '손절했어' → '관계를 정리했어' */
  Object.keys(D.words).forEach(function (w) {
    var v = D.words[w];
    var std = (typeof v === "string") ? v : v[0];
    var note = (typeof v === "string") ? "" : v[1];
    if (typeof v !== "string" && v[2]) MOD[w] = v[2];
    if (typeof v !== "string" && v[3]) VERB[w] = v[3];
    if (!(key(w) in TABLE)) TABLE[key(w)] = w;
    NOTE[w] = note;
    D.words[w] = std;
  });

  var PUNCT = ".,!?~;:…'\"()[]<>ㅋㅎㅠㅜ";
  function stripTail(s) {
    var e = s.length;
    while (e > 0 && PUNCT.indexOf(s.charAt(e - 1)) >= 0) e--;
    return s.slice(0, e);
  }

  function matchToken(token) {
    var core = stripTail(token);
    if (!core) return null;
    for (var i = 0; i < JOSA.length; i++) {
      var jo = JOSA[i];
      if (jo && core.slice(-jo.length) !== jo) continue;
      var stem = jo ? core.slice(0, core.length - jo.length) : core;
      if (!stem) continue;
      var slang = TABLE[key(stem)];
      if (!slang) continue;
      /* 변이는 글자를 '더하지'(반복·띄어쓰기·점) 빼지 않는다. 그래서 문장에 쓰인
         형태가 표제어보다 짧으면 같은 말일 수 없다. ('아'가 '아아'로 잡히던 문제) */
      if (toJamo(stem).length < toJamo(slang).length) continue;
      if (slang.length === 1 && !MONO_OK[jo]) continue;
      var std = D.words[slang];
      var newJo = PAIRS[jo] ? pickJosa(std, PAIRS[jo]) : jo;
      return {
        slang: slang, standard: std, stem: stem, note: NOTE[slang] || "",
        replacement: std + newJo + token.slice(core.length)
      };
    }
    return null;
  }

  /* 어절 단위로 훑으면서 신조어 구간만 갈아끼운다 */
  function convertLocal(text) {
    var re = /\S+/g, spans = [], m;
    while ((m = re.exec(text)) !== null) spans.push([m.index, m.index + m[0].length, m[0]]);
    var out = "", hits = [], cursor = 0, i = 0;
    while (i < spans.length) {
      var s = spans[i][0], e = spans[i][1], hit = null;
      if (i + 1 < spans.length) {              /* 띄어쓰기가 낀 경우: 두 어절을 붙여서 */
        hit = matchToken(spans[i][2] + spans[i + 1][2]);
        if (hit) e = spans[i + 1][1];
      }
      if (!hit) hit = matchToken(spans[i][2]);
      if (hit) {
        out += text.slice(cursor, s) + hit.replacement;
        cursor = e;
        hits.push(hit);
        i += (e !== spans[i][1]) ? 2 : 1;
      } else i++;
    }
    out += text.slice(cursor);
    return { result: out, hits: hits, source: hits.length ? "dict" : "none" };
  }

  /* ── LSTM 탐지 모델 ─────────────────────────
     tagger.js 의 가중치로 양방향 LSTM을 브라우저에서 직접 계산한다 (lstm_pipeline.py 와 같은 규칙).
       ① 글자마다 O/B/I → 바꿀 신조어 자리 (같은 단어라도 문맥상 원래 뜻이면 표시 안 함)
       ② 뜻이 둘인 말(각·딜·힐)은 어느 뜻인지
       ③ 일반/주의/비하
     그다음 사전이 찾은 자리를 표준어로 바꾸고 조사를 맞춘다. */
  var M = window.CUCKOO_LSTM || null;
  var NN = null;

  function b64ToInt8(s) {
    var bin = atob(s), out = new Int8Array(bin.length);
    for (var i = 0; i < bin.length; i++) {
      var v = bin.charCodeAt(i);
      out[i] = v > 127 ? v - 256 : v;
    }
    return out;
  }
  function deq(q, scales, rows, cols, perRow) {
    var W = new Float32Array(rows * cols);
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        W[r * cols + c] = q[r * cols + c] * (perRow ? scales[r] : scales[c]);
      }
    }
    return W;
  }
  function initNN() {
    if (NN || !M) return NN;
    var E = M.E, H = M.H, Din = E + M.nFeat, G = 4 * H;
    function lstm(p) {
      return { Wx: deq(b64ToInt8(p.Wx), p.sx, Din, G, false),
               Wh: deq(b64ToInt8(p.Wh), p.sh, H, G, false),
               b: Float32Array.from(p.b) };
    }
    var keys = {};
    Object.keys(D.words).concat(Object.keys(M.ctx))
      .sort(function (a, b) { return b.length - a.length; })
      .forEach(function (w) { var k = key(w); if (!(k in keys)) keys[k] = w; });
    var exact = {}, byFirst = {};
    Object.keys(D.words).sort(function (a, b) { return b.length - a.length; })
      .forEach(function (w) { var k = key(w); if (!(k in exact)) exact[k] = w; });
    Object.keys(exact).forEach(function (k) {
      if (k.length >= 7) (byFirst[k.charAt(0)] = byFirst[k.charAt(0)] || []).push([k, exact[k]]);
    });
    var ctxKey = {};
    Object.keys(M.ctx).forEach(function (w) { ctxKey[key(w)] = w; });
    NN = {
      E: E, H: H, Din: Din,
      emb: deq(b64ToInt8(M.emb), M.embS, M.V, E, true),
      fwd: lstm(M.fwd), bwd: lstm(M.bwd),
      tagW: Float32Array.from(M.tagW), tagB: Float32Array.from(M.tagB),
      senseW: Float32Array.from(M.senseW), senseB: Float32Array.from(M.senseB),
      noteW: Float32Array.from(M.noteW), noteB: Float32Array.from(M.noteB),
      keys: keys, exact: exact, byFirst: byFirst, ctxKey: ctxKey
    };
    return NN;
  }

  function sig(x) { return 1 / (1 + Math.exp(-x)); }
  function softmax(z) {
    var m = Math.max.apply(null, z), s = 0, o = [];
    for (var i = 0; i < z.length; i++) { o[i] = Math.exp(z[i] - m); s += o[i]; }
    for (var j = 0; j < z.length; j++) o[j] /= s;
    return o;
  }
  function argmax(p) {
    var k = 0;
    for (var i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;
    return k;
  }
  function affine(v, W, b, n) {               /* v(D) · W(D×n) + b */
    var o = Array.from(b);
    for (var d = 0; d < v.length; d++) {
      var x = v[d];
      for (var j = 0; j < n; j++) o[j] += x * W[d * n + j];
    }
    return o;
  }
  function runLSTM(X, T, p, reverse) {
    var H = NN.H, Din = NN.Din, G = 4 * H;
    var hs = new Float32Array(T * H), h = new Float32Array(H), c = new Float32Array(H),
        a = new Float32Array(G);
    for (var k = 0; k < T; k++) {
      var t = reverse ? T - 1 - k : k;
      a.set(p.b);
      for (var d = 0; d < Din; d++) {
        var xv = X[t * Din + d];
        if (xv === 0) continue;
        for (var g = 0, wo = d * G; g < G; g++) a[g] += xv * p.Wx[wo + g];
      }
      for (var d2 = 0; d2 < H; d2++) {
        var hv = h[d2];
        if (hv === 0) continue;
        for (var g2 = 0, wo2 = d2 * G; g2 < G; g2++) a[g2] += hv * p.Wh[wo2 + g2];
      }
      for (var j = 0; j < H; j++) {
        var f = sig(a[j]), gg = Math.tanh(a[H + j]), ii = sig(a[2 * H + j]), o = sig(a[3 * H + j]);
        c[j] = f * c[j] + gg * ii;
        h[j] = o * Math.tanh(c[j]);
      }
      hs.set(h, t * H);
    }
    return hs;
  }

  /* 글자 배열 위에서 어절 나누기 (이모지도 한 글자로 센다) */
  function isSpace(ch) { return /\s/.test(ch); }
  function tokens(chars) {
    var out = [], i = 0;
    while (i < chars.length) {
      if (isSpace(chars[i])) { i++; continue; }
      var s = i;
      while (i < chars.length && !isSpace(chars[i])) i++;
      out.push([s, i]);
    }
    return out;
  }
  function rstripP(chars, s, e) {
    while (e > s && M.punct.indexOf(chars[e - 1]) >= 0) e--;
    return e;
  }
  function endsWith(str, jo) { return str.length >= jo.length && str.slice(str.length - jo.length) === jo; }

  /* 사전 힌트: '이 자리에 사전 단어가 있다' (tagger_common.CandidateScanner 와 같은 규칙) */
  function stemLen(core) {
    var cc = Array.from(core);
    for (var i = 0; i < M.josa.length; i++) {
      var jo = M.josa[i];
      if (jo && !endsWith(core, jo)) continue;
      var stem = jo ? cc.slice(0, cc.length - Array.from(jo).length).join("") : core;
      if (!stem) continue;
      var w = NN.keys[key(stem)];
      if (w && toJamo(stem).length >= toJamo(w).length) return Array.from(stem).length;
    }
    return 0;
  }
  function scanCandidates(chars) {
    var toks = tokens(chars), out = [], i = 0;
    while (i < toks.length) {
      var s = toks[i][0], e = toks[i][1];
      var ce = rstripP(chars, s, e), core = chars.slice(s, ce).join("");
      if (i + 1 < toks.length) {
        var s2 = toks[i + 1][0], e2 = toks[i + 1][1];
        var core2 = chars.slice(s2, rstripP(chars, s2, e2)).join("");
        var n2 = stemLen(core + core2), nc = ce - s;
        if (n2 > nc) { out.push([s, s2 + (n2 - nc)]); i += 2; continue; }
      }
      var n = stemLen(core);
      if (n) out.push([s, s + n]);
      i++;
    }
    return out;
  }

  function lstmPredict(chars) {
    var T = Math.min(chars.length, M.maxlen);
    if (!T) return [];
    var E = NN.E, H = NN.H, Din = NN.Din, D = 2 * H;
    var X = new Float32Array(T * Din);
    for (var t = 0; t < T; t++) {
      var id = M.vocab[chars[t]];
      if (id === undefined) id = 1;
      X.set(NN.emb.subarray(id * E, id * E + E), t * Din);
    }
    scanCandidates(chars).forEach(function (c) {
      if (c[0] >= T) return;
      X[c[0] * Din + E] = 1;
      for (var u = c[0]; u < Math.min(c[1], T); u++) X[u * Din + E + 1] = 1;
    });
    var hf = runLSTM(X, T, NN.fwd, false), hb = runLSTM(X, T, NN.bwd, true);
    var rows = [], P = [], tag = [];
    for (var t2 = 0; t2 < T; t2++) {
      var v = new Float32Array(D);
      v.set(hf.subarray(t2 * H, t2 * H + H), 0);
      v.set(hb.subarray(t2 * H, t2 * H + H), H);
      rows.push(v);
      var p = softmax(affine(v, NN.tagW, NN.tagB, 3));
      P.push(p); tag.push(argmax(p));
    }
    var spans = [], s = -1;
    for (var t3 = 0; t3 < T; t3++) {
      var k = tag[t3];
      if (k === 1 || (k === 2 && s < 0)) { if (s >= 0) spans.push([s, t3]); s = t3; }
      else if (k === 0 && s >= 0) { spans.push([s, t3]); s = -1; }
    }
    if (s >= 0) spans.push([s, T]);
    return spans.map(function (sp) {
      var pool = new Float32Array(D), conf = 0;
      for (var u = sp[0]; u < sp[1]; u++) {
        for (var d = 0; d < D; d++) pool[d] += rows[u][d];
        conf += P[u][1] + P[u][2];
      }
      var len = sp[1] - sp[0];
      for (var d2 = 0; d2 < D; d2++) pool[d2] /= len;
      return { s: sp[0], e: sp[1], conf: conf / len,
               note: softmax(affine(pool, NN.noteW, NN.noteB, 3)),
               sense: softmax(affine(pool, NN.senseW, NN.senseB, 2)) };
    });
  }

  function editDistance(a, b, cap) {
    if (Math.abs(a.length - b.length) > cap) return cap + 1;
    var prev = [];
    for (var j = 0; j <= b.length; j++) prev.push(j);
    for (var i = 1; i <= a.length; i++) {
      var cur = [i], mn = i;
      for (var j2 = 1; j2 <= b.length; j2++) {
        cur.push(Math.min(prev[j2] + 1, cur[j2 - 1] + 1, prev[j2 - 1] + (a.charAt(i - 1) !== b.charAt(j2 - 1) ? 1 : 0)));
        if (cur[j2] < mn) mn = cur[j2];
      }
      if (mn > cap) return cap + 1;
      prev = cur;
    }
    return prev[b.length];
  }
  function dictLookup(stem) {                  /* 모델이 정한 자리라 오타 1개까지 허용 */
    var k = key(stem);
    if (!k) return null;
    var w = NN.exact[k];
    if (w) return toJamo(stem).length >= toJamo(w).length ? w : null;
    if (k.length < 7) return null;
    var best = null, bd = 2;
    (NN.byFirst[k.charAt(0)] || []).forEach(function (pair) {
      if (Math.abs(pair[0].length - k.length) <= 1) {
        var dd = editDistance(k, pair[0], 1);
        if (dd < bd) { best = pair[1]; bd = dd; }
      }
    });
    return best;
  }
  var NOTE_NAMES = ["", "주의", "비하"];
  function resolve(surface, senseP) {
    var w = NN.ctxKey[key(surface.replace(/ /g, ""))];
    if (w) {
      var senses = M.ctx[w];
      var pick = senses.length === 1 ? 0 : (senseP[1] > senseP[0] ? 1 : 0);
      return { slang: w, standard: senses[pick][1], dictNote: senses[pick][2], modifier: senses[pick][3] || "",
               verb: senses[pick][4] || "",
               sense: senses.length > 1 ? pick : null, senses: senses.length };
    }
    var sl = dictLookup(surface);
    if (sl) return { slang: sl, standard: D.words[sl], dictNote: NOTE[sl] || "", modifier: MOD[sl] || "",
                     verb: VERB[sl] || "", sense: null, senses: 1 };
    return null;
  }
  function candidateBounds(chars, s, e) {     /* 모델이 고른 어절 안에서 정확한 끝자리는 사전이 맞춘다 */
    var ts = s; while (ts > 0 && !isSpace(chars[ts - 1])) ts--;
    var te = e; while (te < chars.length && !isSpace(chars[te])) te++;
    var ce = rstripP(chars, ts, te), out = [], core = chars.slice(ts, ce).join("");
    M.josa.forEach(function (jo) {
      if (jo && !endsWith(core, jo)) return;
      var c2 = ce - Array.from(jo).length;
      if (c2 > ts && c2 > s) out.push([ts, c2]);
    });
    if (te < chars.length && e >= ce - 1) {
      var ns = te; while (ns < chars.length && isSpace(chars[ns])) ns++;
      var ne = ns; while (ne < chars.length && !isSpace(chars[ne])) ne++;
      var nce = rstripP(chars, ns, ne), ncore = chars.slice(ns, nce).join("");
      M.josa.forEach(function (jo) {
        if (jo && !endsWith(ncore, jo)) return;
        var c3 = nce - Array.from(jo).length;
        if (c3 > ns) out.push([ts, c3]);
      });
    }
    out.push([s, e]);
    /* 앞에 강조 접두어가 붙은 경우: '개밤티다' → '밤티' */
    out.slice().forEach(function (b) {
      if (INTENS.indexOf(chars[b[0]]) >= 0 && b[1] - b[0] >= 3 && (b[0] === 0 || isSpace(chars[b[0] - 1]))) out.push([b[0] + 1, b[1]]);
    });
    return out;
  }
  var INTENS = ["개", "핵", "존"];
  var CHI_TO_HA = { "치": "하", "쳐": "해", "쳤": "했", "칠": "할", "친": "한", "침": "함", "칩": "합" };
  function wordStem(chars, s, e) {
    var ts = s; while (ts > 0 && !isSpace(chars[ts - 1])) ts--;
    var te = e; while (te < chars.length && !isSpace(chars[te])) te++;
    var ce = rstripP(chars, ts, te), core = chars.slice(ts, ce).join("");
    for (var i = 0; i < M.josa.length; i++) {
      var jo = M.josa[i], n = Array.from(jo).length;
      if (jo && endsWith(core, jo) && ce - n - ts >= 2 && ce - n > s) return [ts, ce - n];
    }
    return [ts, Math.max(ce, e)];
  }
  /* 신조어 바로 뒤에 조사 없이 띄어 쓰고 명사가 오면 꾸밈 형태 (tagger_common.use_modifier 와 같은 규칙) */
  function useModifier(chars, e) {
    if (e >= chars.length || !isSpace(chars[e])) return false;
    var ns = e; while (ns < chars.length && isSpace(chars[ns])) ns++;
    var ne = ns; while (ne < chars.length && !isSpace(chars[ne])) ne++;
    var nxt = chars.slice(ns, ne).join("");
    if (!nxt || !(nxt.charAt(0) >= "가" && nxt.charAt(0) <= "힣")) return false;
    if (nxt === "그" || nxt === "그자체" || nxt === "인정" || nxt === "ㅇㅈ") return false;
    for (var i = 0; i < PRED_START.length; i++) if (nxt.indexOf(PRED_START[i]) === 0) return false;
    return true;
  }
  // 뒤에 오는 말이 서술어로 보이면 꾸밈 형태를 쓰지 않는다 ('갓생 살자', '인싸 되고 싶어')
  var PRED_START = ["같", "처럼", "되", "돼", "됐", "될", "살", "하", "해", "했", "할", "지키", "없", "있", "아니", "맞",
                    "인정", "최고", "미쳤", "실화", "그 자체", "이야", "이다", "중"];
  function okTail(chars, e) {
    var j = e; while (j < chars.length && !isSpace(chars[j])) j++;
    var rest = chars.slice(e, rstripP(chars, e, j)).join("");
    return rest === "" || M.josa.indexOf(rest) >= 0 || /^[하해했할한함합]/.test(rest);
  }
  function attachJosa(std, rest) {
    var rc = Array.from(rest), e = rc.length;
    while (e > 0 && M.punct.indexOf(rc[e - 1]) >= 0) e--;
    var core = rc.slice(0, e).join("");
    if (Object.prototype.hasOwnProperty.call(M.alt, core)) return pickJosa(std, M.alt[core]) + rc.slice(e).join("");
    return rest;
  }

  function convertLSTM(text) {
    initNN();
    var chars = Array.from(text);
    var preds = lstmPredict(chars), taken = [], hits = [], unknown = [];
    function overlaps(a, b) { return taken.some(function (x) { return a < x[1] && b > x[0]; }); }
    preds.forEach(function (pr) {
      var s = pr.s, e = pr.e, r = null;
      var cands = candidateBounds(chars, s, e);
      var badForm = false;
      for (var i = 0; i < cands.length; i++) {
        if (overlaps(cands[i][0], cands[i][1])) continue;
        r = resolve(chars.slice(cands[i][0], cands[i][1]).join(""), pr.sense);
        if (r && M.ctx[r.slang] && !okTail(chars, cands[i][1])) { r = null; badForm = true; continue; }
        if (r) { s = cands[i][0]; e = cands[i][1]; break; }
      }
      if (!r && badForm) return;      /* 문맥 단어 뒤에 조사가 아닌 게 붙으면 다른 단어 (직관적으로) */
      if (overlaps(s, e)) return;
      taken.push([s, e]);
      var surface = chars.slice(s, e).join("");
      var modelNote = NOTE_NAMES[argmax(pr.note)];
      if (!r) {
        if (pr.conf < 0.8 || surface.trim().length < 2) return;
        var ws = wordStem(chars, s, e);          /* 사전에 없는 말은 어절의 조사 앞까지 보여 준다 */
        unknown.push({ surface: chars.slice(ws[0], ws[1]).join(""), note: modelNote, conf: pr.conf });
        return;
      }
      hits.push({ s: s, e: e, slang: r.slang, standard: r.standard, modifier: r.modifier, verb: r.verb || "", stem: surface,
                  note: r.dictNote || modelNote, modelNote: modelNote, conf: pr.conf,
                  sense: r.sense, senses: r.senses });
    });
    /* 뒤에서부터 바꾼다 */
    var outChars = chars.slice();
    hits.slice().sort(function (a, b) { return b.s - a.s; }).forEach(function (h) {
      if (h.s > 0 && INTENS.indexOf(outChars[h.s - 1]) >= 0 && (h.s === 1 || isSpace(outChars[h.s - 2]))) {
        /* '개밤티다' → '정말 못생긴 모습이다' */
        h.s -= 1; h.standard = "정말 " + h.standard;
        if (h.modifier) h.modifier = "정말 " + h.modifier;
        if (h.verb) h.verb = "정말 " + h.verb;
      }
      var j = h.e; while (j < outChars.length && !isSpace(outChars[j])) j++;
      if (h.verb && CHI_TO_HA[outChars[h.e]]) {   /* '손절치지 마' → '관계를 정리하지 마' */
        outChars = outChars.slice(0, h.s).concat(Array.from(h.verb + CHI_TO_HA[outChars[h.e]]), outChars.slice(h.e + 1));
        h.replacement = h.standard = h.verb;
        return;
      }
      if (h.modifier && j === h.e && useModifier(outChars, h.e)) {
        outChars = outChars.slice(0, h.s).concat(Array.from(h.modifier), outChars.slice(h.e));
        h.replacement = h.standard = h.modifier;
        return;
      }
      var rest = outChars.slice(h.e, j).join("");
      if (h.verb && (/^[하해했할한함합당]/.test(rest) ||
                     (/쟁이$/.test(h.standard) && j === h.e && isSpace(outChars[j] || "") && /^[하해했]/.test(outChars[j + 1] || "")))) {   /* '손민수 하지 마' → '따라 하지 마' */   /* '궁예하는' → '근거 없이 추측하는' */
        outChars = outChars.slice(0, h.s).concat(Array.from(h.verb), outChars.slice(h.e));
        h.replacement = h.standard = h.verb;
        return;
      }
      outChars = outChars.slice(0, h.s).concat(Array.from(h.standard + attachJosa(h.standard, rest)), outChars.slice(j));
      h.replacement = h.standard;
    });
    hits.sort(function (a, b) { return a.s - b.s; });
    /* 문맥 판단: 문맥 단어가 있는데 바꾸지 않은 경우 → 원래 뜻으로 판단한 것 */
    var kept = [];
    tokens(chars).forEach(function (tk) {
      var word = chars.slice(tk[0], tk[1]).join("");
      Object.keys(M.ctx).forEach(function (w) {
        if (word.indexOf(w) === 0 && !taken.some(function (x) { return x[0] < tk[1] && x[1] > tk[0]; }) &&
            kept.indexOf(w) < 0) kept.push(w);
      });
    });
    var letters = chars.filter(function (ch) { return !isSpace(ch); }).length || 1;
    var covered = hits.reduce(function (n, h) { return n + (h.e - h.s); }, 0) +
                  unknown.reduce(function (n, u) { return n + Array.from(u.surface).length; }, 0);
    return { result: outChars.join(""), hits: hits, unknown: unknown, kept: kept,
             density: covered / letters,
             source: hits.length ? "lstm" : (unknown.length ? "lstm-unknown" : "none") };
  }
  window.__cuckooConvert = function (t) { return convertLSTM(t); };   /* 검증용 */

  /* ── 그리기 ────────────────────────────── */
  function esc(s) {
    return s.replace(/[&<>]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c];
    });
  }

  function paintOutput(text, hits) {
    var terms = Array.from(new Set(hits.map(function (hit) { return hit.standard; })))
      .filter(Boolean)
      .sort(function (a, b) { return b.length - a.length; });
    var fragment = document.createDocumentFragment();
    var cursor = 0;
    while (terms.length && cursor < text.length) {
      var nearest = null;
      terms.forEach(function (term) {
        var index = text.indexOf(term, cursor);
        if (index >= 0 && (!nearest || index < nearest.index)) {
          nearest = { term: term, index: index };
        }
      });
      if (!nearest) break;
      fragment.append(text.slice(cursor, nearest.index));
      var mark = document.createElement("span");
      mark.className = "new";
      mark.textContent = nearest.term;
      fragment.append(mark);
      cursor = nearest.index + nearest.term.length;
    }
    fragment.append(text.slice(cursor));
    out.replaceChildren(fragment);
    out.classList.remove("empty");
  }

  var LABEL = { dict: "사전에서 찾음", model: "신경망이 생성", none: "바꿀 말 없음",
                offline: "사전에서 찾음 (오프라인)" };

  /* 배지: 사전에 있는 신조어와, 아직 사전에 없는 '신신조어'를 따로 센다 */
  function modeText(res) {
    if (res.source === "none") return "바꿀 말 없음";
    if (res.source && res.source.indexOf("lstm") === 0) {
      var k = (res.hits || []).length, pct = " · 문장의 " + Math.round(100 * (res.density || 0)) + "%";
      return k ? "신조어 " + k + "개" + pct : "";
    }
    return LABEL[res.source] || "";
  }
  function newText(res) {
    var u = (res.unknown || []).length;
    if (!u) return "";
    var pct = (res.hits || []).length ? "" : " · 문장의 " + Math.round(100 * (res.density || 0)) + "%";
    return "✦ 신신조어 " + u + "개" + pct;
  }

  function render(res, offline) {
    var hits = res.hits || [];
    paintOutput(res.result, hits);
    mode.textContent = res.source && res.source.indexOf("lstm") === 0 || res.source === "none" && res.kept
      ? modeText(res)
      : (LABEL[res.source === "dict" && offline ? "offline" : res.source] || "");
    if (modeNew) {
      var nt = newText(res);
      modeNew.textContent = nt;
      modeNew.hidden = !nt;
    }
    copyBtn.hidden = !res.result;

    /* 안내와 경고: 경고(비하·주의)를 먼저, 참고 안내를 나중에. 조사는 받침에 맞춘다 */
    function eunNeun(w) { return esc(w) + "</b>" + pickJosa(w, "은/는"); }
    var html = "";
    hits.forEach(function (h) {
      if (h.note === "비하") {
        html += '<p class="note block">🚫 <b>' + eunNeun(h.slang) +
          " 누군가를 깎아내리는 말이야. 이 말은 쓰지 않았으면 좋겠어 🐦</p>";
      } else if (h.note === "주의") {
        html += '<p class="note caution">⚠️ <b>' + eunNeun(h.slang) +
          " 듣는 사람이 기분 나쁠 수도 있으니까 쓸 땐 조심해 줘! 🐦</p>";
      }
    });
    (res.unknown || []).forEach(function (u) {
      html += '<p class="note' + (u.note === "비하" ? " block" : "") + '">' +
        (u.note === "비하" ? "🚫 " : "") + "뻐꾹! <b>" + eunNeun(u.surface) +
        " 아직 사전에 없는 신신조어 같아. 뜻은 아직 몰라서 그대로 뒀어" +
        (u.note === "비하" ? ". 누군가를 깎아내리는 말일 수도 있어" : "") + " 🐦</p>";
    });
    (res.kept || []).forEach(function (w) {
      html += '<p class="note">뻐꾹! <b>' + eunNeun(w) +
        " 여기선 원래 뜻으로 쓰인 것 같아서 그대로 뒀어 🐦</p>";
    });
    if (res.source === "model") {
      html += '<p class="note">뻐꾹! 사전에 없는 말이라 뜻을 짐작해 봤어. 아직 내 사전에 없는 말일지도 몰라 🐦</p>';
    } else if (res.source === "none" && !(res.kept || []).length) {
      html += '<p class="note">뻐꾹! 바꿀 말이 없어. 이 문장은 그대로 써도 돼! 🐦</p>';
    }
    notes.innerHTML = html;

    /* 찾은 말 목록 */
    if (!hits.length) { words.innerHTML = ""; }
    else {
      var ARROW = '<svg class="w-arrow" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
        '<path d="M4 12h15M13 6l6 6-6 6"/></svg>';
      var w = '<div class="words-head"><h2>찾은 말</h2><span class="words-count">' + hits.length + "개</span></div>" +
              '<ul class="word-list">';
      hits.forEach(function (h, i) {
        var tone = h.note === "비하" ? "block" : (h.note === "주의" ? "care" : "");
        w += '<li class="word' + (tone ? " tone-" + tone : "") + '" style="--i:' + i + '">' +
          '<p class="w-pair"><span class="w-from">' + esc(h.slang) + "</span>" + ARROW +
          '<span class="w-to">' + esc(h.standard) + "</span></p>";
        if (h.stem && h.stem !== h.slang) {
          w += '<p class="w-meta">문장에서는 <b>' + esc(h.stem) + "</b>(으)로 쓰였어요</p>";
        }
        if (h.senses > 1) {
          w += '<p class="w-meta">뜻이 둘인 말이라 문맥을 보고 골랐어요</p>';
        }
        w += "</li>";
      });
      words.innerHTML = w + "</ul>";
    }

  }

  /* ── 서버 우선, 실패하면 브라우저 사전 ──────── */
  function convert() {
    if (go.disabled) return;
    var text = input.value.trim();
    if (!text) {
      out.textContent = "풀이 결과가 여기에 표시돼요.";
      out.classList.add("empty");
      answer.classList.add("is-empty");
      mode.textContent = ""; notes.innerHTML = ""; words.innerHTML = "";
      if (modeNew) modeNew.hidden = true;
      copyBtn.hidden = true;
      input.focus();
      return;
    }
    /* LSTM 모델이 있으면 브라우저 안에서 바로 계산한다 (서버 불필요) */
    if (M) {
      answer.classList.remove("is-empty");
      var res;
      try { res = convertLSTM(text); } catch (err) { res = convertLocal(text); }
      render(res, true);
      return;
    }
    if (window.location.protocol === "file:") {
      answer.classList.remove("is-empty");
      render(convertLocal(text), true);
      return;
    }
    go.disabled = true;
    chips.querySelectorAll("button").forEach(function (button) { button.disabled = true; });
    copyBtn.hidden = true;
    answer.setAttribute("aria-busy", "true");
    go.textContent = "푸는 중";

    var done = function (res, offline) {
      answer.classList.remove("is-empty");
      render(res, offline);
      answer.removeAttribute("aria-busy");
      go.disabled = false;
      chips.querySelectorAll("button").forEach(function (button) { button.disabled = false; });
      go.textContent = "풀이하기";
    };

    fetch("/convert", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text, mode: "hybrid" })
    })
      .then(function (r) { if (!r.ok) throw new Error("bad"); return r.json(); })
      .then(function (j) {
        if (!j || typeof j.result !== "string" || j.error) throw new Error("Invalid conversion result");
        (j.hits || []).forEach(function (h) { h.note = h.note || NOTE[h.slang] || ""; });
        done(j, false);
      })
      .catch(function () { done(convertLocal(text), true); });
  }

  /* ── 예문 ──────────────────────────────────
     전부 사전으로 변환되는지 확인한 문장만 넣었다.
     kind 는 새로고침할 때 종류를 골고루 섞기 위한 것:
     one 한 개 · multi 여러 개 · var 변이형 · warn 비하·주의  */
  var POOL = [
    { kind: "one", label: "스불재", text: "시험 전날 놀았더니 스불재야" },
    { kind: "one", label: "오운완", text: "오운완 인증합니다ㅋㅋ" },
    { kind: "one", label: "점메추", text: "점메추 좀 해줘" },
    { kind: "one", label: "분좋카", text: "분좋카 찾는다며 여긴 어디야?" },
    { kind: "one", label: "띵작", text: "이 영화 진짜 띵작이야" },
    { kind: "one", label: "역대급", text: "어제 콘서트 역대급이었어" },
    { kind: "one", label: "케바케", text: "케바케니까 너무 걱정 마" },
    { kind: "one", label: "억텐", text: "그거 완전 억텐이었는데" },
    { kind: "one", label: "국룰", text: "이건 국룰이지" },
    { kind: "one", label: "혼코노", text: "주말에 혼코노 갔다 왔어" },
    { kind: "one", label: "럭키비키", text: "완전 럭키비키네" },
    { kind: "one", label: "꾸안꾸", text: "나 요즘 꾸안꾸로 입어" },
    { kind: "one", label: "텅장", text: "이번 달은 텅장이라 못 가" },
    { kind: "one", label: "저메추", text: "오늘 저메추 좀" },
    { kind: "one", label: "중꺾마", text: "아무튼 중꺾마" },
    { kind: "one", label: "추구미", text: "완전 추구미야" },
    { kind: "one", label: "짤", text: "그 짤 진짜 웃겨" },
    { kind: "one", label: "머선129", text: "이거 실화냐 머선129" },
    { kind: "one", label: "오저치고", text: "오저치고 어때?" },
    { kind: "one", label: "월급루팡", text: "그 사람 월급루팡이야" },
    { kind: "one", label: "손절", text: "손절이 답이었어" },
    { kind: "one", label: "많관부", text: "많관부 드립니다" },
    { kind: "one", label: "당모치", text: "당모치지" },
    { kind: "one", label: "반모", text: "반모 가능?" },

    { kind: "multi", label: "갓생 · 워라밸", text: "갓생이랑 워라밸 둘 다 챙기고 싶어" },
    { kind: "multi", label: "오운완 · 저메추", text: "오운완 하고 저메추 받으려고" },
    { kind: "multi", label: "플렉스 · 텅장", text: "플렉스 해 버렸어 텅장 됐다" },
    { kind: "multi", label: "분좋카 · 점메추", text: "분좋카에서 점메추 받았어" },

    { kind: "var", label: "오운완완완", text: "오운완완완 했다", tag: "오운완" },
    { kind: "var", label: "갓생생생", text: "갓생생생 살자", tag: "갓생" },

    { kind: "warn", tone: "block", mark: "🚫", label: "비하 표현",
      text: "옆자리 맘충 때문에 카페가 시끄러웠어" },
    { kind: "warn", tone: "block", mark: "🚫", label: "비하 표현",
      text: "급식충들 너무 시끄러워" },
    { kind: "warn", tone: "care", mark: "⚠️", label: "주의 표현",
      text: "그 사람 어그로가 심해" },
    { kind: "warn", tone: "care", mark: "⚠️", label: "주의 표현",
      text: "밤티 케이크다" },
    { kind: "warn", tone: "care", mark: "⚠️", label: "주의 표현",
      text: "우리 부장님 완전 꼰대야" },
    { kind: "one", label: "신신조어", text: "새로 이사 간 집 완전 숲세권이야" },

    /* 문맥 판단: 같은 단어의 두 쓰임을 짝으로 보여 준다 (LSTM이 한쪽만 바꾸는지) */
    { kind: "ctx", pair: "라떼", label: "라떼 · 옛날 얘기", text: "라떼는 말이야 다 걸어 다녔어" },
    { kind: "ctx", pair: "라떼", label: "라떼 · 음료", text: "카페에서 바닐라 라떼 마셨어" },
    { kind: "ctx", pair: "사이다", label: "사이다 · 속 시원한 말", text: "그 대답 완전 사이다였어" },
    { kind: "ctx", pair: "사이다", label: "사이다 · 음료", text: "편의점에서 사이다 하나 사 왔어" },
    { kind: "ctx", pair: "고구마", label: "고구마 · 답답함", text: "전개가 완전 고구마야" },
    { kind: "ctx", pair: "고구마", label: "고구마 · 음식", text: "할머니가 고구마 쪄 주셨어" },
    { kind: "ctx", pair: "직관", label: "직관 · 경기 관람", text: "주말에 야구 직관 가자" },
    { kind: "ctx", pair: "직관", label: "직관 · 직감", text: "직관적으로 이해가 됐어" },
    { kind: "ctx", pair: "힐", label: "힐 · 게임", text: "힐 좀 줘 피 없어" },
    { kind: "ctx", pair: "힐", label: "힐 · 구두", text: "결혼식이라 힐 신었어" },
    { kind: "ctx", pair: "각", label: "각 · 그럴 상황", text: "이번 시험 망할 각이다" },
    { kind: "ctx", pair: "각", label: "각 · 자세", text: "오늘은 각 잡고 공부한다" },
    { kind: "ctx", pair: "장원영", label: "장원영 · 예쁘다", text: "이거 장원영 케이크다" },
    { kind: "ctx", pair: "장원영", label: "장원영 · 사람", text: "아이브 장원영 컴백했대" },
    { kind: "ctx", pair: "당근", label: "당근 · 물론", text: "갈 거냐고? 당근이지" },
    { kind: "ctx", pair: "당근", label: "당근 · 음식", text: "카레에 당근 넣었어" },
    { kind: "ctx", pair: "역주행", label: "역주행 · 인기", text: "이 노래 요즘 역주행 중이래" },
    { kind: "ctx", pair: "역주행", label: "역주행 · 도로", text: "고속도로에서 역주행하는 차를 봤어" },
    { kind: "ctx", pair: "손민수", label: "손민수 · 따라쟁이", text: "나 언니 손민수야" },
    { kind: "ctx", pair: "손민수", label: "손민수 · 사람", text: "손민수 선생님 수업 재밌어" },
    { kind: "one", label: "국룰 조합", text: "떡볶이에 김밥은 국룰 조합이지" },
    { kind: "one", label: "인싸 친구", text: "인싸 친구가 생겼어" }
  ];

  // 종류별로 몇 개씩 뽑을지. 새로고침해도 기능이 골고루 보이게 한다.
  // 변이형·여러 개부터 뽑고 남은 자리를 한 개짜리로 채운다.
  var RECIPE = [["multi", 1], ["var", 1], ["warn", 1], ["one", 2]];   // + 문맥 판단 짝 1쌍
  var shown = [];   // 방금 보여 준 문장. 연달아 같은 게 나오지 않게 피한다.

  function tagsOf(s) { return (s.tag || s.label).split(" · "); }

  function sample(kind, count, used) {
    var all = POOL.filter(function (s) {
      return s.kind === kind && tagsOf(s).every(function (t) { return !used[t]; });
    });
    var fresh = all.filter(function (s) { return shown.indexOf(s.text) < 0; });
    var left = (fresh.length >= count ? fresh : all).slice(), out = [];
    while (out.length < count && left.length) {
      var s = left.splice(Math.floor(Math.random() * left.length), 1)[0];
      out.push(s);
      tagsOf(s).forEach(function (t) { used[t] = true; });
      left = left.filter(function (x) { return tagsOf(x).every(function (t) { return !used[t]; }); });
    }
    return out;
  }

  var lastPair = "";
  function pickPair() {
    var pairs = [];
    POOL.forEach(function (s) { if (s.pair && pairs.indexOf(s.pair) < 0 && s.pair !== lastPair) pairs.push(s.pair); });
    lastPair = pairs[Math.floor(Math.random() * pairs.length)];
    return POOL.filter(function (s) { return s.pair === lastPair; });
  }

  function drawSamples() {
    var picked = [], used = {};
    RECIPE.forEach(function (r) { picked = picked.concat(sample(r[0], r[1], used)); });
    for (var i = picked.length - 1; i > 0; i--) {         // 보여 주는 순서도 섞는다
      var j = Math.floor(Math.random() * (i + 1));
      var t = picked[i]; picked[i] = picked[j]; picked[j] = t;
    }
    picked = picked.concat(pickPair());                    // 짝 예문은 나란히 맨 뒤에
    shown = picked.map(function (s) { return s.text; });

    chips.textContent = "";
    var pairBox = null;
    picked.forEach(function (s) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = s.mark ? s.mark + " " + s.label : s.label;
      if (s.tone) b.className = "chip-" + s.tone;
      if (s.pair) b.className = "chip-pair";            // 같은 단어 두 쓰임: 점선으로 묶어 보이게
      b.title = s.text;
      b.addEventListener("click", function () {
        input.value = s.text;
        updateCount();
        convert();
      });
      if (s.pair) {                                       // 같은 말의 두 쓰임은 한 묶음으로
        if (!pairBox) {
          pairBox = document.createElement("span");
          pairBox.className = "pair-group";
          pairBox.setAttribute("role", "group");
          pairBox.setAttribute("aria-label", "같은 말, 다른 뜻");
          var cap = document.createElement("span");
          cap.className = "pair-cap";
          cap.textContent = "같은 말, 다른 뜻";
          pairBox.appendChild(cap);
          chips.appendChild(pairBox);
        }
        pairBox.appendChild(b);
      } else chips.appendChild(b);
    });
  }

  drawSamples();
  if (shuffleBtn) {
    shuffleBtn.addEventListener("click", function () {
      drawSamples();
      shuffleBtn.classList.remove("spin");
      void shuffleBtn.offsetWidth;        // 연속 클릭에도 애니메이션이 다시 돌게
      shuffleBtn.classList.add("spin");
    });
  }

  /* ── 자잘한 것들 ───────────────────────── */
  function updateCount() { count.textContent = input.value.length + " / 500"; }
  input.addEventListener("input", updateCount);
  input.addEventListener("keydown", function (e) {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); convert(); }
  });
  go.addEventListener("click", convert);
  function copyFromPage(text) {
    var field = document.createElement("textarea");
    field.value = text;
    field.readOnly = true;
    field.style.position = "fixed";
    field.style.opacity = "0";
    document.body.append(field);
    field.select();
    try {
      if (!document.execCommand("copy")) throw new Error("Copy unavailable");
    } finally {
      field.remove();
      copyBtn.focus();
    }
  }

  /* 짧게 떴다 사라지는 알림 */
  var toast = $("toast"), hideTimer, removeTimer;
  function showToast(message) {
    if (!toast) return;
    clearTimeout(hideTimer);
    clearTimeout(removeTimer);
    toast.textContent = message;
    toast.classList.remove("leaving");
    toast.hidden = false;
    hideTimer = setTimeout(function () {
      toast.classList.add("leaving");
      removeTimer = setTimeout(function () { toast.hidden = true; }, 240);
    }, 1700);
  }

  copyBtn.addEventListener("click", async function () {
    var text = out.textContent;
    try {
      try {
        await navigator.clipboard.writeText(text);
      } catch (error) {
        copyFromPage(text);
      }
      showToast("복사했어요 🐦");
    } catch (error) {
      showToast("복사할 수 없어요");
    }
  });

  out.classList.add("empty");
  answer.classList.add("is-empty");
  updateCount();
  $("dictcount").textContent = "신조어 " + Object.keys(D.words).length.toLocaleString("ko-KR") + "개";
})();
