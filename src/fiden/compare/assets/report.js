/* fiden gate report: sorting, filtering, the theme, and each case's diff and runs.
   No dependencies. Every piece of case data is put on the page as a text node, never as markup. */
(function () {
  "use strict";

  // ---- the diff (exported for tests: fidenDiff) --------------------------------------------------
  var WORD = /\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu;

  function tokens(text, gran) {
    if (gran === "char") return Array.from(text);
    return text.match(WORD) || [];
  }

  function merge(ops) {
    var out = [];
    for (var i = 0; i < ops.length; i++) {
      var op = ops[i];
      if (!op[1]) continue;
      var last = out[out.length - 1];
      if (last && last[0] === op[0]) last[1] += op[1];
      else out.push([op[0], op[1]]);
    }
    return out;
  }

  // Myers' O(ND) diff on token arrays: [[0|-1|1, text]], or null past maxD edits.
  function myers(a, b, maxD) {
    var n = a.length, m = b.length, max = n + m;
    if (!max) return [];
    var limit = Math.min(max, maxD), off = max + 1;
    var v = new Int32Array(2 * max + 3), trace = [];
    for (var d = 0; d <= limit; d++) {
      trace.push(v.slice(off - d, off + d + 1));
      for (var k = -d; k <= d; k += 2) {
        var x = (k === -d || (k !== d && v[off + k - 1] < v[off + k + 1])) ? v[off + k + 1] : v[off + k - 1] + 1;
        var y = x - k;
        while (x < n && y < m && a[x] === b[y]) { x++; y++; }
        v[off + k] = x;
        if (x >= n && y >= m) return back(trace, a, b, n, m);
      }
    }
    return null;
  }

  function back(trace, a, b, x, y) {
    var ops = [];
    for (var d = trace.length - 1; d > 0; d--) {
      var w = trace[d], k = x - y;
      var prevK = (k === -d || (k !== d && w[k - 1 + d] < w[k + 1 + d])) ? k + 1 : k - 1;
      var px = w[prevK + d], py = px - prevK;
      while (x > px && y > py) { ops.push([0, a[x - 1]]); x--; y--; }
      if (x === px) { ops.push([1, b[y - 1]]); y--; } else { ops.push([-1, a[x - 1]]); x--; }
    }
    while (x > 0 && y > 0) { ops.push([0, a[x - 1]]); x--; y--; }
    ops.reverse();
    return merge(ops);
  }

  // Short equal runs between two changes read as noise: fold them into the change.
  // (In a word diff: a lone space or a word of up to three letters between two changes.)
  function tidy(ops, gran) {
    var short = gran === "char" ? function (t) { return t.length <= 2; } : function (t) { return t.length <= 3 || !t.trim(); };
    for (var pass = 0; pass < 3; pass++) {
      var out = [];
      for (var i = 0; i < ops.length; i++) {
        var op = ops[i];
        if (op[0] === 0 && i > 0 && i < ops.length - 1 && short(op[1]) && op[1].indexOf("\n") < 0 && ops[i - 1][0] !== 0 && ops[i + 1][0] !== 0) {
          out.push([-1, op[1]], [1, op[1]]);
        } else out.push(op);
      }
      // each run of changes as one deletion then one insertion
      var norm = [], dels = "", inss = "";
      for (var j = 0; j <= out.length; j++) {
        var o = out[j];
        if (o && o[0] === -1) { dels += o[1]; continue; }
        if (o && o[0] === 1) { inss += o[1]; continue; }
        if (dels) norm.push([-1, dels]);
        if (inss) norm.push([1, inss]);
        dels = inss = "";
        if (o) norm.push(o);
      }
      ops = merge(norm);
    }
    return ops;
  }

  function diff(a, b, gran) {
    var ta = tokens(a, gran), tb = tokens(b, gran), s = 0;
    while (s < ta.length && s < tb.length && ta[s] === tb[s]) s++;
    var ea = ta.length, eb = tb.length;
    while (ea > s && eb > s && ta[ea - 1] === tb[eb - 1]) { ea--; eb--; }
    var mid = myers(ta.slice(s, ea), tb.slice(s, eb), gran === "char" ? 2500 : 4000);
    var coarse = false;
    if (mid === null) { // too different to align token by token: one replacement
      coarse = true;
      mid = [[-1, ta.slice(s, ea).join("")], [1, tb.slice(s, eb).join("")]];
    }
    var ops = merge([[0, ta.slice(0, s).join("")]].concat(mid, [[0, ta.slice(ea).join("")]]));
    return { ops: tidy(ops, gran), coarse: coarse };
  }

  if (typeof module !== "undefined" && module.exports) { module.exports = { diff: diff, tokens: tokens }; return; }
  window.fidenDiff = diff;

  // ---- page --------------------------------------------------------------------------------------
  var root = document.documentElement;
  var dataEl = document.getElementById("fiden-data");
  var data = dataEl ? JSON.parse(dataEl.textContent) : { cases: [] };

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }

  // theme: auto (the system's), light, dark
  var themeBtn = document.getElementById("theme");
  var THEMES = ["auto", "light", "dark"], NAMES = { auto: "Auto", light: "Light", dark: "Dark" };
  function applyTheme(t) {
    if (t === "auto") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", t);
    if (themeBtn) {
      var tv = themeBtn.querySelector(".tv");
      if (tv) tv.textContent = NAMES[t]; else themeBtn.textContent = "Theme: " + NAMES[t];
      themeBtn.setAttribute("aria-label", "Color theme: " + NAMES[t] + " (change)");
      themeBtn.dataset.theme = t;
    }
  }
  var saved = "auto";
  try { saved = localStorage.getItem("fiden-theme") || "auto"; } catch (e) { /* file:// without storage */ }
  if (THEMES.indexOf(saved) < 0) saved = "auto";
  applyTheme(saved);
  if (themeBtn) themeBtn.addEventListener("click", function () {
    var t = THEMES[(THEMES.indexOf(themeBtn.dataset.theme || "auto") + 1) % THEMES.length];
    applyTheme(t);
    try { localStorage.setItem("fiden-theme", t); } catch (e) { /* ignore */ }
  });

  // the sticky table header sits under the sticky page header
  var top = document.getElementById("top");
  function setTop() { if (top) root.style.setProperty("--top-h", top.offsetHeight + "px"); }
  setTop();
  if (window.ResizeObserver && top) new ResizeObserver(setTop).observe(top);

  var table = document.getElementById("case-table");
  if (!table) return;
  var wrap = table.parentNode;
  function setWrap() { root.style.setProperty("--wrap-w", wrap.clientWidth + "px"); }
  setWrap();
  if (window.ResizeObserver) new ResizeObserver(setWrap).observe(wrap);
  var tbody = table.tBodies[0];
  var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr.row"));
  var detailOf = {};
  rows.forEach(function (r) { detailOf[r.dataset.i] = document.getElementById("d-" + r.dataset.i); });
  var emptyRow = document.getElementById("empty-row");
  var showing = document.getElementById("showing");
  var state = { filter: "all", query: "" };

  function matches(r) {
    var f = state.filter;
    if (f === "score_worse") { if (r.dataset.sdir !== "-1") return false; }
    else if (f !== "all" && r.dataset.class !== f) return false;
    return !state.query || r.dataset.search.indexOf(state.query) >= 0;
  }

  function apply() {
    var n = 0;
    rows.forEach(function (r) {
      var ok = matches(r);
      r.hidden = !ok;
      var d = detailOf[r.dataset.i];
      if (d) d.hidden = !ok || !r.classList.contains("open");
      if (ok) n++;
    });
    if (emptyRow) emptyRow.hidden = n > 0;
    if (showing) showing.textContent = "Showing " + n + " of " + rows.length + " cases";
  }

  Array.prototype.forEach.call(document.querySelectorAll(".chip[data-filter]"), function (chip, _, all) {
    chip.addEventListener("click", function () {
      state.filter = chip.dataset.filter;
      Array.prototype.forEach.call(document.querySelectorAll(".chip[data-filter]"), function (c) {
        c.setAttribute("aria-pressed", String(c === chip));
      });
      apply();
    });
  });
  var search = document.getElementById("case-search");
  if (search) search.addEventListener("input", function () { state.query = search.value.trim().toLowerCase(); apply(); });

  // sorting: missing values always last; ties keep the "regressions first" order
  var sortState = { key: null, dir: 1 };
  Array.prototype.forEach.call(table.querySelectorAll("button.sort"), function (btn) {
    btn.addEventListener("click", function () {
      var key = btn.dataset.key;
      if (sortState.key === key) sortState.dir = -sortState.dir;
      else { sortState.key = key; sortState.dir = Number(btn.dataset.first || 1); }
      var text = btn.dataset.type === "text";
      var sorted = rows.slice().sort(function (a, b) {
        var va = a.dataset["k" + key], vb = b.dataset["k" + key];
        var ma = va === undefined || va === "", mb = vb === undefined || vb === "";
        if (ma !== mb) return ma ? 1 : -1;
        var c = 0;
        if (!ma) c = text ? va.localeCompare(vb, undefined, { numeric: true, sensitivity: "base" }) : Number(va) - Number(vb);
        return c * sortState.dir || Number(a.dataset.krank) - Number(b.dataset.krank);
      });
      sorted.forEach(function (r) { tbody.appendChild(r); var d = detailOf[r.dataset.i]; if (d) tbody.appendChild(d); });
      if (emptyRow) tbody.appendChild(emptyRow);
      Array.prototype.forEach.call(table.querySelectorAll("thead th"), function (th) {
        var b = th.querySelector("button.sort");
        var on = b && b.dataset.key === sortState.key;
        if (b) th.setAttribute("aria-sort", on ? (sortState.dir > 0 ? "ascending" : "descending") : "none");
        var ind = th.querySelector(".ind");
        if (ind) ind.textContent = on ? (sortState.dir > 0 ? "▲" : "▼") : "";
      });
    });
  });

  // ---- one case's detail -------------------------------------------------------------------------
  function seg(label, options, current, onPick) {
    var wrap = el("div", "seg-wrap");
    var lab = el("span", "seg-label", label);
    var g = el("div", "seg");
    g.setAttribute("role", "group");
    g.setAttribute("aria-label", label);
    options.forEach(function (o) {
      var b = el("button", null, o[1]);
      b.type = "button";
      b.setAttribute("aria-pressed", String(o[0] === current));
      if (o[2]) { b.disabled = true; b.title = o[2]; }
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(g.children, function (x) { x.setAttribute("aria-pressed", String(x === b)); });
        onPick(o[0]);
      });
      g.appendChild(b);
    });
    wrap.appendChild(lab);
    wrap.appendChild(g);
    return wrap;
  }

  function fill(pre, ops, keep) {
    ops.forEach(function (op) {
      if (keep.indexOf(op[0]) < 0) return;
      if (op[0] === 0) pre.appendChild(document.createTextNode(op[1]));
      else pre.appendChild(el(op[0] < 0 ? "del" : "ins", null, op[1]));
    });
  }

  function textOf(t) { return t && t.output !== null && t.output !== undefined ? String(t.output) : null; }

  function pane(title, sub) {
    var box = el("div", "pane");
    var h = el("div", "pane-h");
    h.appendChild(el("span", null, title));
    if (sub) h.appendChild(el("span", null, sub));
    box.appendChild(h);
    return box;
  }

  function runCard(side, t, sideName) {
    var card = el("div", "run");
    var h = el("h4");
    h.appendChild(el("span", null, sideName + (t ? " · trial " + (t.trial + 1) : "")));
    if (t) {
      var b = t.unscored ? el("span", "badge na", "unscored") : t.passed ? el("span", "badge pass", "✓ pass") : el("span", "badge fail", "✗ fail");
      h.appendChild(b);
    }
    card.appendChild(h);
    if (!t) { card.appendChild(el("div", "missing", side === "candidate" ? "The candidate did not run this case." : "No run.")); return card; }
    var kv = el("dl", "kv");
    function add(k, v) { if (v === null || v === undefined || v === "") return; kv.appendChild(el("dt", null, k)); kv.appendChild(el("dd", "num", v)); }
    add("Score", t.score_text);
    add("Latency", t.latency_text);
    add("Tokens", t.tokens_text);
    add("Model calls", t.calls_text);
    add("Cost", t.usd_text);
    add("Replay", t.replay_text);
    add("Trace", t.trace);
    add("Error class", t.error_class);
    card.appendChild(kv);
    if (t.detail) card.appendChild(el("p", "why", t.detail));
    if (t.error) card.appendChild(el("p", "err", "Error: " + t.error));
    if (t.spans && t.spans.length) {
      var ul = el("ul", "spans");
      ul.setAttribute("aria-label", sideName + " trace outline");
      t.spans.forEach(function (s) {
        var li = el("li");
        li.appendChild(el("span", "k", s.kind));
        var nm = el("span", "nm");
        nm.style.paddingLeft = (Math.min(s.depth, 12) * 12) + "px";
        nm.appendChild(document.createTextNode(s.name));
        if (s.error) nm.appendChild(el("span", "e", " ✗ error"));
        if (s.replay) nm.appendChild(el("span", "rp", s.replay));
        nm.title = s.name;
        li.appendChild(nm);
        li.appendChild(el("span", "t", s.t));
        ul.appendChild(li);
      });
      card.appendChild(ul);
    }
    return card;
  }

  function buildDetail(box) {
    var c = data.cases[Number(box.dataset.i)];
    if (!c) return;
    var ntr = Math.max(c.base.length, c.candidate.length, 1);
    var st = { cmp: "bc", gran: "word", layout: "inline", trial: 0 };
    var meta = el("div", "meta");
    function m(k, v) { if (!v) return; var s = el("span"); s.appendChild(document.createTextNode(k + " ")); s.appendChild(el("b", null, v)); meta.appendChild(s); }
    m("Case", c.case);
    if (c.group !== c.case) m("Group", c.group);
    if (c.tags && c.tags.length) m("Tags", c.tags.join(", "));
    m("Trials", c.base.length + " base · " + c.candidate.length + " candidate");
    box.appendChild(meta);
    if (c.input) {
      var inp = el("details", "input");
      inp.appendChild(el("summary", null, "Input"));
      inp.appendChild(el("pre", "text mono", c.input));
      box.appendChild(inp);
    }
    var noExp = c.expected ? null : "This case has no expected value";
    var controls = el("div", "controls");
    controls.appendChild(seg("Compare", [["bc", "Base → Candidate"], ["eb", "Expected → Base", noExp], ["ec", "Expected → Candidate", noExp]], st.cmp, function (v) { st.cmp = v; draw(); }));
    controls.appendChild(seg("Diff", [["word", "Words"], ["char", "Characters"]], st.gran, function (v) { st.gran = v; draw(); }));
    controls.appendChild(seg("Layout", [["inline", "Inline"], ["sbs", "Side by side"]], st.layout, function (v) { st.layout = v; draw(); }));
    if (ntr > 1) {
      var opts = [];
      for (var i = 0; i < ntr; i++) opts.push([i, String(i + 1)]);
      controls.appendChild(seg("Trial", opts, 0, function (v) { st.trial = v; draw(); }));
    }
    var stat = el("span", "diffstat");
    stat.setAttribute("aria-live", "polite");
    controls.appendChild(stat);
    box.appendChild(controls);
    var out = el("div", "diff");
    box.appendChild(out);
    var legend = el("div", "legend");
    var l1 = el("span"); l1.appendChild(el("del", null, "removed")); l1.appendChild(document.createTextNode(" struck through"));
    var l2 = el("span"); l2.appendChild(el("ins", null, "added")); l2.appendChild(document.createTextNode(" underlined"));
    legend.appendChild(l1); legend.appendChild(l2);
    box.appendChild(legend);
    var runs = el("div", "runs");
    box.appendChild(runs);

    function draw() {
      var tb = c.base[st.trial] || null, tc = c.candidate[st.trial] || null;
      var left, right, ln, rn;
      if (st.cmp === "bc") { left = textOf(tb); right = textOf(tc); ln = "Base output"; rn = "Candidate output"; }
      else if (st.cmp === "eb") { left = c.expected; right = textOf(tb); ln = "Expected"; rn = "Base output"; }
      else { left = c.expected; right = textOf(tc); ln = "Expected"; rn = "Candidate output"; }
      out.textContent = "";
      stat.textContent = "";
      if (left === null || right === null || left === undefined || right === undefined) {
        var who = left === null || left === undefined ? ln : rn;
        out.appendChild(el("div", "missing", who + ": nothing to compare" + (st.cmp !== "eb" && !tc ? " (the candidate did not run this case)" : "") + "."));
      } else {
        var r = diff(left, right, st.gran);
        var dels = 0, inss = 0;
        r.ops.forEach(function (op) { if (op[0] < 0) dels += op[1].length; else if (op[0] > 0) inss += op[1].length; });
        stat.textContent = (dels || inss ? "+" + inss.toLocaleString() + " / −" + dels.toLocaleString() + " characters" : "identical") + (r.coarse ? " · too different to align, shown as one replacement" : "");
        if (st.layout === "inline") {
          var p = pane(ln + " → " + rn);
          var pre = el("pre", "text mono");
          fill(pre, r.ops, [0, -1, 1]);
          p.appendChild(pre);
          out.appendChild(p);
        } else {
          var grid = el("div", "sbs");
          var pl = pane(ln), pr = pane(rn);
          var a = el("pre", "text mono"), b = el("pre", "text mono");
          fill(a, r.ops, [0, -1]);
          fill(b, r.ops, [0, 1]);
          pl.appendChild(a); pr.appendChild(b);
          grid.appendChild(pl); grid.appendChild(pr);
          out.appendChild(grid);
        }
      }
      runs.textContent = "";
      runs.appendChild(runCard("base", tb, "Base"));
      runs.appendChild(runCard("candidate", tc, "Candidate"));
    }
    draw();
  }

  function toggle(r) {
    var open = !r.classList.contains("open");
    r.classList.toggle("open", open);
    var btn = r.querySelector(".expand");
    if (btn) btn.setAttribute("aria-expanded", String(open));
    var d = detailOf[r.dataset.i];
    if (!d) return;
    var box = d.querySelector(".detail-in");
    if (open && box && !box.dataset.built) { buildDetail(box); box.dataset.built = "1"; }
    d.hidden = !open;
  }
  rows.forEach(function (r) {
    var btn = r.querySelector(".expand");
    if (btn) btn.addEventListener("click", function () { toggle(r); });
  });

  // #case=ID opens that case
  var m = /^#case=(.+)$/.exec(location.hash || "");
  if (m) {
    var want = decodeURIComponent(m[1]);
    rows.forEach(function (r) { if (r.dataset.kcase === want) { toggle(r); r.scrollIntoView({ block: "center" }); } });
  }
  apply();
})();
