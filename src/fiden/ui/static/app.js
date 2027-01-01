// fiden ui: plain modern JavaScript, no build step, nothing loaded from the web.
// Every value from a trace is put on the page as text (textContent), never as HTML.
"use strict";
(() => {
  // -- tiny DOM helpers ----------------------------------------------------------------------------
  const SVGNS = "http://www.w3.org/2000/svg";
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    setAttrs(el, attrs);
    append(el, kids);
    return el;
  }
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(SVGNS, tag);
    setAttrs(el, attrs);
    append(el, kids);
    return el;
  }
  function setAttrs(el, attrs) {
    if (!attrs) return;
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.setAttribute("class", v);
      else if (k === "text") el.textContent = v;
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v); // CSSOM: allowed by the CSP
      else if (k === "style") el.style.cssText = v; // never a style attribute: the CSP refuses those
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (k === "dataset") Object.assign(el.dataset, v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
  }
  // `old` takes `fresh`'s attributes and children but stays the same element (its listeners are bound to the
  // same id), so a row that changes while the pointer is on it still gets the click
  function morph(old, fresh) {
    for (const a of [...old.attributes]) if (!fresh.hasAttribute(a.name)) old.removeAttribute(a.name);
    for (const a of [...fresh.attributes]) if (old.getAttribute(a.name) !== a.value) old.setAttribute(a.name, a.value);
    old.replaceChildren(...fresh.childNodes);
    return old;
  }
  function put(el, ...kids) { el.replaceChildren(); append(el, kids); } // nulls are skipped, never "null"
  function append(el, kids) {
    for (const k of kids.flat(Infinity)) {
      if (k === null || k === undefined || k === false) continue;
      el.appendChild(typeof k === "string" || typeof k === "number" ? document.createTextNode(String(k)) : k);
    }
  }
  const ICONS = {
    check: ["M20 6 9 17l-5-5"],
    x: ["M18 6 6 18", "M6 6l12 12"],
    alert: ["M12 9v4", "M12 17h.01", "M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"],
    minus: ["M5 12h14"],
    help: ["M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3", "M12 17h.01", "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z"],
    chevron: ["m6 9 6 6 6-6"],
    back: ["m15 18-6-6 6-6"],
    search: ["M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z", "m21 21-4.3-4.3"],
    sun: ["M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z", "M12 2v2", "M12 20v2", "m4.9 4.9 1.4 1.4", "m17.7 17.7 1.4 1.4", "M2 12h2", "M20 12h2", "m6.3 17.7-1.4 1.4", "m19.1 4.9-1.4 1.4"],
    moon: ["M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9z"],
    monitor: ["M4 4h16a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z", "M8 21h8", "M12 17v4"],
    shield: ["M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"],
    activity: ["M22 12h-4l-3 9L9 3l-3 9H2"],
    graph: ["M6 3a3 3 0 1 0 0 6 3 3 0 0 0 0-6z", "M18 15a3 3 0 1 0 0 6 3 3 0 0 0 0-6z", "M6 9v3a3 3 0 0 0 3 3h6"],
    target: ["M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z", "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z"],
    layers: ["m12 2 10 5-10 5L2 7z", "m2 17 10 5 10-5", "m2 12 10 5 10-5"],
    gate: ["M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z", "m9 12 2 2 4-4"],
    copy: ["M9 9h11v11H9z", "M5 15H4V4h11v1"],
    ext: ["M15 3h6v6", "M10 14 21 3", "M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"],
    inbox: ["M22 12h-6l-2 3h-4l-2-3H2", "M5.5 5.1 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.5-6.9A2 2 0 0 0 16.8 4H7.2a2 2 0 0 0-1.7 1.1z"],
    rocket: ["M4.5 16.5c-1.5 1.3-2 5-2 5s3.7-.5 5-2c.7-.8.7-2.1-.1-2.9a2.2 2.2 0 0 0-2.9-.1z", "m12 15-3-3a22 22 0 0 1 2-3.9A12.9 12.9 0 0 1 22 2c0 2.7-.8 7.5-6 11a22.4 22.4 0 0 1-4 2z", "M9 12H4s.6-3 2-4c1.6-1.1 5 0 5 0", "M12 15v5s3-.6 4-2c1.1-1.6 0-5 0-5"],
    users: ["M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2", "M9 3a4 4 0 1 0 0 8 4 4 0 0 0 0-8z", "M22 21v-2a4 4 0 0 0-3-3.9", "M16 3.1a4 4 0 0 1 0 7.8"],
    clock: ["M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z", "M12 6v6l4 2"],
  };
  function icon(name) {
    const el = s("svg", { viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" });
    for (const d of ICONS[name] || []) el.appendChild(s("path", { d }));
    return el;
  }

  // -- formatting ------------------------------------------------------------------------------------
  const nf = new Intl.NumberFormat();
  function fmtMs(ms) {
    if (ms === null || ms === undefined || Number.isNaN(ms)) return "–";
    if (ms < 0.01) return "<0.01 ms";
    if (ms < 1) return `${ms.toFixed(2)} ms`;
    if (ms < 1000) return `${Math.round(ms)} ms`;
    if (ms < 60000) return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
    const m = Math.floor(ms / 60000);
    return `${m}m ${Math.round((ms % 60000) / 1000)}s`;
  }
  function fmtTok(n) {
    if (!n) return "0";
    return n >= 10000 ? `${(n / 1000).toFixed(1)}k` : nf.format(n);
  }
  function fmtCost(c) {
    if (c === null || c === undefined) return null;
    if (c === 0) return "$0";
    if (c < 0.01) return `$${c.toPrecision(2)}`;
    return `$${c.toFixed(c < 1 ? 3 : 2)}`;
  }
  function pct(x, digits = 0) {
    if (x === null || x === undefined) return "–";
    return `${(x * 100).toFixed(digits)}%`;
  }
  function signed(x, digits = 1) {
    if (x === null || x === undefined) return "–";
    const v = x.toFixed(digits);
    return x > 0 ? `+${v}` : x < 0 ? `\u2212${v.slice(1)}` : v;
  }
  function ago(ts) {
    if (!ts) return "";
    const d = Date.now() / 1000 - ts;
    if (d < 0) return "now";
    if (d < 45) return `${Math.max(1, Math.round(d))}s ago`;
    if (d < 3600) return `${Math.round(d / 60)}m ago`;
    if (d < 86400) return `${Math.round(d / 3600)}h ago`;
    if (d < 86400 * 30) return `${Math.round(d / 86400)}d ago`;
    return new Date(ts * 1000).toLocaleDateString();
  }
  const stamp = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : "");
  const STATUS = {
    running: { label: "Running", icon: null },
    passed: { label: "Passed", icon: "check" },
    failed: { label: "Failed", icon: "x" },
    error: { label: "Crashed", icon: "alert" },
    unscored: { label: "Unscored", icon: "minus" },
  };
  function statusIcon(st) {
    const el = h("span", { class: `st-icon s-${st}`, role: "img", "aria-label": (STATUS[st] || STATUS.unscored).label });
    const name = (STATUS[st] || {}).icon;
    if (name) el.appendChild(icon(name));
    return el;
  }
  function statusBadge(st) {
    const meta = STATUS[st] || STATUS.unscored;
    return h("span", { class: `badge s-${st}` }, meta.icon ? icon(meta.icon) : h("span", { class: "st-icon s-running", "aria-hidden": "true" }), meta.label);
  }
  const KIND_LABEL = { llm: "llm", tool: "tool", agent: "agent", retriever: "ret", component: "cmp" };
  const kindPill = (k) => h("span", { class: `kind k-${KIND_LABEL[k] ? k : "component"}`, title: k }, KIND_LABEL[k] || k || "cmp");

  // -- JSON, messages ----------------------------------------------------------------------------------
  function codeBlock(value, extraClass = "") {
    const pre = h("pre", { class: `code ${extraClass}`, tabindex: "0" });
    if (typeof value === "string") {
      pre.textContent = value;
      return pre;
    }
    let text;
    try { text = JSON.stringify(value, null, 2); } catch { text = String(value); }
    if (text === undefined) text = String(value);
    const re = /("(?:\\.|[^"\\])*")(\s*:)?|\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b|\b(true|false|null)\b/g;
    let last = 0;
    for (const m of text.matchAll(re)) {
      if (m.index > last) pre.appendChild(document.createTextNode(text.slice(last, m.index)));
      if (m[1] !== undefined) {
        pre.appendChild(h("span", { class: m[2] ? "k" : "s" }, m[1]));
        if (m[2]) pre.appendChild(document.createTextNode(m[2]));
      } else if (m[3] !== undefined) pre.appendChild(h("span", { class: "n" }, m[3]));
      else pre.appendChild(h("span", { class: "l" }, m[4]));
      last = m.index + m[0].length;
    }
    if (last < text.length) pre.appendChild(document.createTextNode(text.slice(last)));
    return pre;
  }
  const isMsg = (m) => m && typeof m === "object" && !Array.isArray(m) && typeof m.role === "string";
  function messagesOf(inputs) {
    let v = inputs;
    if (v && typeof v === "object" && !Array.isArray(v)) {
      for (const key of ["messages", "input", "prompt", "conversation"]) {
        if (Array.isArray(v[key]) && v[key].some(isMsg)) { v = v[key]; break; }
      }
      if (isMsg(v)) v = [v];
    }
    if (Array.isArray(v) && v.length && v.every((m) => isMsg(m) || (Array.isArray(m) && m.every(isMsg)))) return v.flat();
    return null;
  }
  function contentText(c) {
    if (typeof c === "string") return c;
    if (Array.isArray(c)) {
      return c.map((p) => (typeof p === "string" ? p : p && typeof p.text === "string" ? p.text : JSON.stringify(p, null, 2))).join("\n");
    }
    if (c === null || c === undefined) return "";
    return JSON.stringify(c, null, 2);
  }
  function toolCallsOf(m) {
    const calls = m && (m.tool_calls || m.toolCalls || m.function_call && [m.function_call]);
    if (!Array.isArray(calls)) return [];
    return calls.map((c) => {
      const f = c.function || c;
      let args = f.arguments ?? f.args ?? f.input ?? null;
      if (typeof args === "string") { try { args = JSON.parse(args); } catch { /* shown as text */ } }
      return { name: f.name || c.name || "call", args };
    });
  }
  function messageCard(m, opts = {}) {
    const role = String(m.role || "message").toLowerCase();
    const body = contentText(m.content ?? m.text ?? "");
    const card = h("div", { class: `msg ${role}` },
      h("div", { class: "role" }, role, m.name ? h("span", { class: "muted", style: { textTransform: "none", fontWeight: 500 } }, m.name) : null));
    if (body || opts.caret) card.appendChild(h("div", { class: `body${opts.caret ? " caret" : ""}` }, body));
    for (const c of toolCallsOf(m)) {
      card.appendChild(h("div", { class: "call" }, h("div", { class: "call-name" }, `${c.name}(\u2026)`), codeBlock(c.args ?? {})));
    }
    return card;
  }

  // -- state -----------------------------------------------------------------------------------------------
  const state = {
    view: "runs",
    runs: new Map(),
    counts: {},
    q: "",
    status: "",
    openId: null,
    trace: null,
    selSpan: null,
    collapsed: new Set(),
    info: {},
    stale: { graph: true, blame: true, failures: true, gates: true, issues: true },
    issueFilter: "active",
    issueId: null,
    cache: {},
    graphSel: null,
    gateKey: null,
    caseFilter: "regression",
    fresh: new Set(),
    pending: [], // live events for the run being loaded
  };
  const main = document.getElementById("main");

  async function api(path) {
    const r = await fetch(path, { headers: { Accept: "application/json" }, cache: "no-store" });
    let body = null;
    try { body = await r.json(); } catch { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
    return body;
  }
  function toast(text) {
    const t = document.getElementById("toast");
    t.textContent = text;
    t.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { t.hidden = true; }, 2600);
  }

  // -- theme --------------------------------------------------------------------------------------------------
  const THEMES = ["system", "light", "dark"];
  function applyTheme(name) {
    const root = document.documentElement;
    if (name === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", name);
    const btn = document.getElementById("theme");
    put(btn, icon(name === "light" ? "sun" : name === "dark" ? "moon" : "monitor"));
    const label = `Theme: ${name} (click to change)`;
    btn.setAttribute("aria-label", label);
    btn.title = label;
  }
  let theme = localStorage.getItem("fiden-ui-theme") || "system";
  if (!THEMES.includes(theme)) theme = "system";
  applyTheme(theme);
  document.getElementById("theme").addEventListener("click", () => {
    theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    localStorage.setItem("fiden-ui-theme", theme);
    applyTheme(theme);
  });

  // -- routing -------------------------------------------------------------------------------------------------
  const VIEWS = ["runs", "issues", "graph", "blame", "failures", "gates"];
  function parseHash() {
    const parts = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
    const view = VIEWS.includes(parts[0]) ? parts[0] : "runs";
    return { view, a: parts[1] || null, b: parts[2] || null };
  }
  function go(hash, replace = false) {
    if (location.hash === hash) return route();
    if (replace) history.replaceState(null, "", hash);
    else history.pushState(null, "", hash);
    route();
  }
  function route() {
    const r = parseHash();
    const changedView = r.view !== state.view || !main.firstChild;
    state.view = r.view;
    for (const a of document.querySelectorAll(".tabs a")) {
      if (a.dataset.view === r.view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    document.title = `${{ runs: "Runs", issues: "Issues", graph: "System graph", blame: "Blame", failures: "Failure types", gates: "Gates" }[r.view]} \u00b7 fiden ui`;
    if (r.view === "runs") {
      if (changedView) renderRunsShell();
      openRun(r.a, r.b);
    } else {
      state.openId = null;
      if (r.view === "issues") showIssues(r.a);
      else if (r.view === "graph") showGraph();
      else if (r.view === "blame") showBlame();
      else if (r.view === "failures") showFailures();
      else if (r.view === "gates") showGates(r.a);
    }
    if (changedView) main.focus({ preventScroll: true });
  }
  window.addEventListener("popstate", route);
  window.addEventListener("hashchange", route);

  // -- runs list ----------------------------------------------------------------------------------------------
  let listEls = null;
  function renderRunsShell() {
    const input = h("input", { type: "search", placeholder: "Search runs, spans, errors", "aria-label": "Search runs", value: state.q, autocomplete: "off", spellcheck: "false" });
    let timer;
    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(() => { state.q = input.value.trim(); renderList(); }, 120);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); const first = listEls.list.querySelector(".run"); if (first) first.focus(); }
      if (e.key === "Escape") { input.value = ""; state.q = ""; renderList(); }
    });
    const filters = h("div", { class: "filters", role: "group", "aria-label": "Filter by status" });
    const list = h("ul", { class: "run-list", "aria-label": "Runs" });
    const count = h("div", { class: "list-count", "aria-live": "polite" });
    const listPane = h("section", { class: "list-pane", "aria-label": "Runs" },
      h("div", { class: "list-tools" }, h("div", { class: "search" }, icon("search"), input, h("kbd", { "aria-hidden": "true" }, "/")), filters, count),
      list);
    const tracePane = h("section", { class: "trace-pane", "aria-label": "Run" });
    const root = h("div", { class: "runs" }, listPane, tracePane);
    put(main, root);
    listEls = { root, input, filters, list, count, tracePane };
    rowCache.clear();
    list.addEventListener("keydown", (e) => {
      const items = [...list.querySelectorAll(".run")];
      const i = items.indexOf(document.activeElement);
      if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); (items[i + 1] || items[i] || items[0])?.focus(); }
      if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); if (i <= 0) input.focus(); else items[i - 1].focus(); }
    });
    renderList();
    renderTrace();
  }
  const FILTERS = [["", "All"], ["running", "Running"], ["failed", "Failed"], ["error", "Crashed"], ["passed", "Passed"], ["unscored", "Unscored"]];
  function sortedRuns() {
    return [...state.runs.values()].sort((a, b) => (b.status === "running") - (a.status === "running") || (b.start || 0) - (a.start || 0));
  }
  function matches(r) {
    if (state.status && r.status !== state.status) return false;
    if (!state.q) return true;
    const hay = [r.id, r.name, r.title, r.case, r.status, r.error, r.source, r.user, r.session, r.release, r.environment, ...(r.models || [])].join(" ").toLowerCase();
    return state.q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
  }
  let listQueued = false;
  function queueList() {
    if (listQueued) return;
    listQueued = true;
    requestAnimationFrame(() => { listQueued = false; if (state.view === "runs" && listEls) renderList(); });
  }
  function renderList() {
    if (!listEls) return;
    const all = sortedRuns();
    const counts = {};
    for (const r of all) counts[r.status] = (counts[r.status] || 0) + 1;
    put(listEls.filters, ...FILTERS.filter(([k]) => !k || counts[k] || state.status === k).map(([k, label]) =>
      h("button", { type: "button", "aria-pressed": String(state.status === k), onclick: () => { state.status = k; renderList(); } },
        label, h("span", { class: "n" }, nf.format(k ? counts[k] || 0 : all.length)))));
    const rows = all.filter(matches);
    const shown = rows.slice(0, 600);
    // keyed: a row that did not change is the same element, so a click or focus on it is never lost
    const want = shown.map((r) => {
      const sig = JSON.stringify([r, r.id === state.openId, ago(r.start)]);
      let row = rowCache.get(r.id);
      if (!row) {
        row = { sig, el: runRow(r) };
        rowCache.set(r.id, row);
      } else if (row.sig !== sig) {
        morph(row.el.firstChild, runRow(r).firstChild);
        row.sig = sig;
      }
      return row.el;
    });
    const keep = new Set(shown.map((r) => r.id));
    for (const id of [...rowCache.keys()]) if (!keep.has(id)) rowCache.delete(id);
    if (rows.length > shown.length) want.push(h("li", { class: "list-more" }, `${nf.format(rows.length - shown.length)} more: search to narrow them down`));
    if (!all.length) want.push(h("li", { class: "placeholder" }, "No runs yet. They appear here the moment your agent starts one."));
    else if (!rows.length) want.push(h("li", { class: "placeholder" }, "No run matches."));
    const list = listEls.list;
    want.forEach((el, i) => { if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null); });
    while (list.children.length > want.length) list.lastElementChild.remove();
    listEls.count.textContent = state.q || state.status ? `${nf.format(rows.length)} of ${nf.format(all.length)} runs` : `${nf.format(all.length)} runs`;
  }
  const rowCache = new Map();
  function runRow(r) {
    const sub = [];
    if (r.status === "running") sub.push(h("span", { style: { color: "var(--run)" } }, `${r.spans} span${r.spans === 1 ? "" : "s"} so far`));
    else sub.push(h("span", { class: "num" }, fmtMs(r.ms)));
    if (r.tokens_in || r.tokens_out) sub.push(h("span", { class: "num" }, `${fmtTok(r.tokens_in + r.tokens_out)} tok`));
    if (r.cost_usd !== null && r.cost_usd !== undefined) sub.push(h("span", { class: "num" }, fmtCost(r.cost_usd)));
    if (r.error) sub.push(h("span", { class: "err" }, r.error));
    else sub.push(h("span", null, r.case || r.name || ""));
    const btn = h("button", {
      type: "button", class: `run${state.fresh.has(r.id) ? " fresh" : ""}`, "data-id": r.id,
      "aria-current": String(r.id === state.openId),
      "aria-label": `${(STATUS[r.status] || STATUS.unscored).label}: ${r.title || r.name || r.id}`,
      onclick: () => go(`#/runs/${encodeURIComponent(r.id)}`),
    }, h("span", { class: "st" }, statusIcon(r.status)), h("span", { class: "title", title: r.title || "" }, r.title || r.name || r.id),
      h("span", { class: "when", title: stamp(r.start) }, r.status === "running" ? "live" : ago(r.start)), h("span", { class: "sub" }, sub));
    return h("li", null, btn);
  }

  // -- one run ------------------------------------------------------------------------------------------------
  let traceReq = 0;
  async function openRun(id, spanId) {
    if (!listEls) return;
    listEls.root.classList.toggle("has-trace", !!id);
    if (id !== state.openId) {
      state.openId = id;
      state.trace = null;
      state.collapsed = new Set();
      state.selSpan = spanId || null;
      state.pending = [];
      for (const el of listEls.list.querySelectorAll(".run")) el.setAttribute("aria-current", String(el.dataset.id === id));
      renderTrace();
      if (!id) return;
      await loadTrace(id);
      if (!state.selSpan && state.trace && state.trace.spans.length) {
        const firstErr = state.trace.spans.find((x) => x.status === "error");
        state.selSpan = (firstErr || state.trace.spans[0]).id;
        renderTrace();
      }
    } else if (spanId && spanId !== state.selSpan) {
      selectSpan(spanId, false);
    }
  }
  async function loadTrace(id) {
    const req = ++traceReq;
    try {
      const t = await api(`/api/runs/${encodeURIComponent(id)}`);
      if (req !== traceReq || state.openId !== id) return;
      state.trace = t;
      // events that came while the request was out may be newer than what it returned
      const missed = state.pending;
      state.pending = [];
      renderTrace();
      for (const [kind, d] of missed) (kind === "spans" ? onSpans : onDelta)(d);
    } catch (e) {
      if (req !== traceReq) return;
      state.trace = { error_loading: String(e.message || e) };
      renderTrace();
    }
  }
  function orderSpans(spans) {
    const ids = new Set(spans.map((x) => x.id));
    const kids = new Map();
    for (const sp of spans) {
      const p = sp.parent && ids.has(sp.parent) ? sp.parent : null;
      if (!kids.has(p)) kids.set(p, []);
      kids.get(p).push(sp);
    }
    for (const list of kids.values()) list.sort((a, b) => (a.start || 0) - (b.start || 0));
    const out = [];
    const seen = new Set();
    const walk = (p, depth) => {
      for (const sp of kids.get(p) || []) {
        if (seen.has(sp.id)) continue;
        seen.add(sp.id);
        out.push([sp, depth, (kids.get(sp.id) || []).length]);
        walk(sp.id, depth + 1);
      }
    };
    walk(null, 0);
    for (const sp of spans) if (!seen.has(sp.id)) out.push([sp, 0, 0]);
    return out;
  }
  const nowS = () => Date.now() / 1000;
  function spanMs(sp, t) {
    if (sp.ms !== null && sp.ms !== undefined) return sp.ms;
    return t && t.start ? Math.max(0, (nowS() - (t.start + (sp.start || 0))) * 1000) : 0;
  }
  function traceSpanMs(t) {
    let end = 0;
    for (const sp of t.spans || []) end = Math.max(end, (sp.start || 0) * 1000 + spanMs(sp, t));
    const ms = t.status === "running" ? Math.max(end, (nowS() - (t.start || nowS())) * 1000) : Math.max(end, t.ms || 0);
    return ms || 1;
  }

  function renderTrace() {
    if (!listEls) return;
    const pane = listEls.tracePane;
    const t = state.trace;
    if (!state.openId) {
      put(pane, emptyState("activity", "Pick a run", state.runs.size
        ? "Select a run on the left to see its spans: model messages, tool calls with their arguments and results, tokens, latency and cost."
        : "Runs appear here the moment your agent starts one.", state.runs.size ? null : liveHelp()));
      return;
    }
    if (!t) {
      put(pane, h("div", { class: "trace-head" }, h("div", { class: "skeleton", style: { width: "40%" } }), h("div", { class: "skeleton", style: { width: "70%" } })));
      return;
    }
    if (t.error_loading) {
      put(pane, emptyState("alert", "This run could not be loaded", t.error_loading));
      return;
    }
    const back = h("button", { type: "button", class: "btn ghost back", onclick: () => go("#/runs"), "aria-label": "Back to runs" }, icon("back"), "Runs");
    const stats = h("div", { class: "stats" });
    fillStats(stats, t);
    const head = h("header", { class: "trace-head" },
      h("div", { class: "row1" }, back, h("h1", { title: t.title || t.name }, t.title || t.name || t.id), statusBadge(t.status)), stats, outcomeBlock(t));
    const tree = h("ul", { class: "tree", role: "tree", "aria-label": "Spans" });
    const treeWrap = h("div", { class: "tree-wrap" },
      h("div", { class: "tree-head", "aria-hidden": "true" }, h("span", null, "Span"), h("span", null, "Timeline"), h("span", null, "Time")), tree);
    const detail = h("section", { class: "detail", "aria-label": "Span detail", tabindex: "-1" });
    put(pane, head, h("div", { class: "trace-body" }, treeWrap, detail));
    state.els = { tree, detail, stats, head };
    renderTree();
    renderDetail();
    tree.addEventListener("keydown", treeKeys);
  }
  function fillStats(el, t) {
    const items = [];
    items.push(h("span", null, h("b", null, t.status === "running" ? fmtMs(traceSpanMs(t)) : fmtMs(t.ms)), " total"));
    items.push(h("span", null, h("b", null, nf.format(t.spans ? t.spans.length : t.spans || 0)), " spans"));
    if (t.llm) items.push(h("span", null, h("b", null, nf.format(t.llm)), ` model call${t.llm === 1 ? "" : "s"}`));
    if (t.tools) items.push(h("span", null, h("b", null, nf.format(t.tools)), ` tool call${t.tools === 1 ? "" : "s"}`));
    if (t.tokens_in || t.tokens_out) items.push(h("span", { title: `${nf.format(t.tokens_in)} in, ${nf.format(t.tokens_out)} out` }, h("b", null, fmtTok(t.tokens_in)), " in \u00b7 ", h("b", null, fmtTok(t.tokens_out)), " out tokens"));
    if (t.cost_usd !== null && t.cost_usd !== undefined) items.push(h("span", null, h("b", null, fmtCost(t.cost_usd)), " cost"));
    if (t.errors) items.push(h("span", { style: { color: "var(--bad)" } }, h("b", { style: { color: "inherit" } }, nf.format(t.errors)), ` error${t.errors === 1 ? "" : "s"}`));
    if (t.models && t.models.length) items.push(h("span", null, t.models.join(", ")));
    if (t.user) items.push(h("span", { title: "The end user, as stored (hashed unless [privacy] user_ids keeps raw ids)" }, "user ", h("b", { class: "mono" }, t.user)));
    if (t.session) items.push(h("span", { title: "The conversation this run belongs to" }, "conversation ", h("b", { class: "mono" }, t.session)));
    if (t.release) items.push(h("span", { title: "The build it ran on: the deploy id, else the commit, else the version" }, "release ", h("b", { class: "mono" }, t.release), t.environment ? ` (${t.environment})` : ""));
    else if (t.environment) items.push(h("span", null, t.environment));
    if (t.start) items.push(h("span", { title: stamp(t.start) }, ago(t.start)));
    items.push(h("button", { type: "button", class: "copy", title: "Copy the trace id", "aria-label": `Copy trace id ${t.id}`, onclick: () => copy(t.id) }, t.id.length > 18 ? `${t.id.slice(0, 16)}\u2026` : t.id));
    put(el, ...items);
  }
  function copy(text) {
    navigator.clipboard?.writeText(text).then(() => toast("Copied"), () => toast(text));
  }
  function outcomeBlock(t) {
    const o = t.outcome || {};
    const lines = [];
    if (t.error) lines.push(["Crashed", h("span", { class: "mono", style: { color: "var(--crash)" } }, t.error)]);
    if (o.detail && o.detail !== t.error) lines.push(["Verdict", o.detail]);
    if (o.expected !== undefined && o.expected !== null) lines.push(["Expected", h("span", { class: "mono" }, typeof o.expected === "string" ? o.expected : JSON.stringify(o.expected))]);
    const fb = o.feedback && typeof o.feedback === "object" ? Object.entries(o.feedback) : [];
    if (fb.length) lines.push(["Feedback", fb.map(([k, v]) => `${k} ${v}`).join(", ") + (o.feedback_reasons ? ` \u2014 ${Object.values(o.feedback_reasons).join("; ")}` : "")]);
    if (!lines.length) return null;
    return h("div", { class: "outcome" }, lines.map(([k, v]) => h("div", { class: "line" }, h("span", null, k), h("span", null, v))));
  }

  function renderTree() {
    const t = state.trace;
    if (!t || !state.els) return;
    const total = traceSpanMs(t);
    const ordered = orderSpans(t.spans || []);
    const hidden = new Set();
    const rows = [];
    const cache = state.els.rows || (state.els.rows = new Map());
    for (const [sp, depth, nkids] of ordered) {
      if (sp.parent && (hidden.has(sp.parent) || state.collapsed.has(sp.parent))) { hidden.add(sp.id); continue; }
      // keyed like the runs list: an unchanged row stays the same element; only its bar and clock move
      const { streamed, ...rest } = sp;
      const sig = JSON.stringify([rest, depth, nkids, sp.id === state.selSpan, state.collapsed.has(sp.id), state.fresh.has(sp.id)]);
      let row = cache.get(sp.id);
      if (!row) { row = { sig, el: spanRow(sp, depth, nkids, t, total) }; cache.set(sp.id, row); }
      else if (row.sig !== sig) { morph(row.el, spanRow(sp, depth, nkids, t, total)); row.sig = sig; }
      else placeBar(row.el, sp, t, total);
      rows.push(row.el);
    }
    if (!rows.length) rows.push(h("li", { class: "placeholder" }, t.status === "running" ? "Waiting for the first span\u2026" : "This run recorded no spans."));
    const tree = state.els.tree;
    rows.forEach((el, i) => { if (tree.children[i] !== el) tree.insertBefore(el, tree.children[i] || null); });
    while (tree.children.length > rows.length) tree.lastElementChild.remove();
  }
  function barBox(sp, t, total) {
    const ms = spanMs(sp, t);
    const left = Math.min(100, ((sp.start || 0) * 1000 / total) * 100);
    return { ms, left, width: Math.max(0.4, Math.min(100 - left, (ms / total) * 100)) };
  }
  function placeBar(el, sp, t, total) {
    const b = barBox(sp, t, total);
    const bar = el.querySelector(".bar");
    if (bar) { bar.style.left = `${b.left}%`; bar.style.width = `${b.width}%`; }
    const dur = el.querySelector(".dur");
    if (dur) dur.firstChild.textContent = fmtMs(b.ms);
  }
  function spanRow(sp, depth, nkids, t, total) {
    const { ms, left, width } = barBox(sp, t, total);
    const running = sp.status === "running";
    const meta = [];
    if (sp.kind === "llm" && (sp.tokens_in || sp.tokens_out)) meta.push(`${fmtTok(sp.tokens_in + sp.tokens_out)} tok`);
    if (sp.replay) meta.push(sp.replay === "hit" ? "replayed" : sp.replay);
    if (sp.attempt) meta.push(`retry ${sp.attempt}`);
    const tw = nkids
      ? h("button", { type: "button", class: "tw", tabindex: "-1", "aria-label": state.collapsed.has(sp.id) ? "Expand" : "Collapse", onclick: (e) => { e.stopPropagation(); toggle(sp.id); } }, icon("chevron"))
      : h("span", { class: "tw", "aria-hidden": "true" });
    const li = h("li", {
      class: `node${state.fresh.has(sp.id) ? " fresh" : ""}`, role: "treeitem", "data-id": sp.id, tabindex: sp.id === state.selSpan ? "0" : "-1",
      "aria-selected": String(sp.id === state.selSpan), "aria-level": String(depth + 1),
      "aria-expanded": nkids ? String(!state.collapsed.has(sp.id)) : null,
      "aria-label": `${sp.kind} ${sp.name}, ${running ? "running" : fmtMs(ms)}${sp.status === "error" ? ", error" : ""}`,
      onclick: () => selectSpan(sp.id),
    },
    h("div", { class: "label", style: { paddingLeft: `${depth * 16}px` } }, tw, kindPill(sp.kind),
      h("span", { class: `name${sp.status === "error" ? " err" : ""}`, title: sp.name }, sp.name),
      sp.status === "error" ? h("span", { class: "badge s-failed", style: { height: "18px", padding: "0 6px", fontSize: "11px" } }, "error") : null,
      meta.length ? h("span", { class: "meta" }, meta.join(" \u00b7 ")) : null),
    h("div", { class: "bar-track", "aria-hidden": "true" }, h("span", { class: `bar${sp.status === "error" ? " err" : ""}${running ? " running" : ""}`, style: { left: `${left}%`, width: `${width}%` } })),
    h("span", { class: "dur" }, running ? h("span", { style: { color: "var(--run)" } }, fmtMs(ms)) : fmtMs(ms)));
    return li;
  }
  function toggle(id) {
    if (state.collapsed.has(id)) state.collapsed.delete(id);
    else state.collapsed.add(id);
    renderTree();
  }
  function visibleNodes() { return [...state.els.tree.querySelectorAll(".node")]; }
  function treeKeys(e) {
    const nodes = visibleNodes();
    const i = nodes.indexOf(document.activeElement);
    if (i < 0) return;
    const cur = nodes[i];
    const id = cur.dataset.id;
    const move = (n) => { if (n) { n.focus(); selectSpan(n.dataset.id); } };
    if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); move(nodes[i + 1]); }
    else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); move(nodes[i - 1]); }
    else if (e.key === "Home") { e.preventDefault(); move(nodes[0]); }
    else if (e.key === "End") { e.preventDefault(); move(nodes[nodes.length - 1]); }
    else if (e.key === "ArrowRight" && cur.getAttribute("aria-expanded") === "false") { e.preventDefault(); toggle(id); }
    else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (cur.getAttribute("aria-expanded") === "true") toggle(id);
      else {
        const sp = (state.trace.spans || []).find((x) => x.id === id);
        const parent = sp && sp.parent && state.els.tree.querySelector(`.node[data-id="${CSS.escape(sp.parent)}"]`);
        move(parent);
      }
    } else if (e.key === "Enter") { e.preventDefault(); state.els.detail.focus(); }
  }
  function selectSpan(id, push = true) {
    if (!state.trace) return;
    state.selSpan = id;
    for (const n of state.els.tree.querySelectorAll(".node")) {
      const on = n.dataset.id === id;
      n.setAttribute("aria-selected", String(on));
      n.tabIndex = on ? 0 : -1;
    }
    renderDetail();
    const hash = `#/runs/${encodeURIComponent(state.openId)}/${encodeURIComponent(id)}`;
    if (push && location.hash !== hash) history.replaceState(null, "", hash);
  }

  function renderDetail() {
    const t = state.trace;
    if (!t || !state.els) return;
    const el = state.els.detail;
    const sp = (t.spans || []).find((x) => x.id === state.selSpan);
    if (!sp) {
      put(el, runIO(t));
      return;
    }
    const ms = spanMs(sp, t);
    const kv = [];
    kv.push(h("span", null, h("b", null, fmtMs(ms)), sp.status === "running" ? " so far" : ""));
    kv.push((sp.start || 0) * 1000 < 0.01 ? h("span", null, "at the start") : h("span", null, "at ", h("b", null, `+${fmtMs(sp.start * 1000)}`)));
    if (sp.model) kv.push(h("span", null, h("b", null, sp.model)));
    if (sp.tokens_in || sp.tokens_out) kv.push(h("span", null, h("b", null, nf.format(sp.tokens_in)), " in \u00b7 ", h("b", null, nf.format(sp.tokens_out)), " out tokens"));
    if (sp.cost_usd !== null && sp.cost_usd !== undefined) kv.push(h("span", null, h("b", null, fmtCost(sp.cost_usd))));
    if (sp.finish_reason) kv.push(h("span", null, "stopped: ", h("b", null, sp.finish_reason)));
    if (sp.component) kv.push(h("span", null, "component ", h("b", null, sp.component)));
    if (sp.replay) kv.push(h("span", null, "replay ", h("b", null, sp.replay)));
    const blocks = [
      h("div", { class: "detail-head" }, kindPill(sp.kind), h("h2", null, sp.name), sp.status === "running" ? statusBadge("running") : sp.status === "error" ? statusBadge("failed") : null),
      h("div", { class: "kv" }, kv),
    ];
    if (sp.error) blocks.push(h("div", { class: "block" }, h("h3", null, sp.error_type ? `Error \u00b7 ${sp.error_type}` : "Error"), h("pre", { class: "err-box" }, sp.error)));
    blocks.push(...ioBlocks(sp));
    const attrs = Object.entries(sp.attrs || {});
    if (attrs.length) {
      blocks.push(h("div", { class: "block" }, h("h3", null, "Attributes"),
        h("table", { class: "attrs" }, h("tbody", null, attrs.map(([k, v]) => h("tr", null, h("td", null, k), h("td", null, typeof v === "string" ? v : JSON.stringify(v))))))));
    }
    put(el, ...blocks);
  }
  function ioBlocks(sp) {
    const out = [];
    const msgs = sp.kind === "llm" ? messagesOf(sp.inputs) : null;
    const running = sp.status === "running";
    if (msgs) {
      out.push(h("div", { class: "block" }, h("h3", null, `Messages \u00b7 ${msgs.length}`), h("div", { class: "msgs" }, msgs.map((m) => messageCard(m)))));
    } else if (sp.inputs !== null && sp.inputs !== undefined) {
      out.push(h("div", { class: "block" }, h("h3", null, sp.kind === "tool" || sp.kind === "retriever" ? "Arguments" : "Input"), codeBlock(sp.inputs)));
    }
    const label = sp.kind === "tool" || sp.kind === "retriever" ? "Result" : sp.kind === "llm" ? "Reply" : "Output";
    if (running && sp.streamed !== undefined) {
      out.push(h("div", { class: "block" }, h("h3", null, `${label} \u00b7 streaming`), h("div", { class: "msgs" }, messageCard({ role: "assistant", content: sp.streamed }, { caret: true }))));
    } else if (running) {
      out.push(h("div", { class: "block" }, h("h3", null, label), h("div", { class: "placeholder", style: { padding: "16px", textAlign: "left" } }, "Running\u2026")));
    } else if (sp.output !== null && sp.output !== undefined) {
      const o = sp.output;
      const asMsg = sp.kind === "llm" && (typeof o === "string" || isMsg(o) || (o && (o.content !== undefined || o.tool_calls)));
      out.push(h("div", { class: "block" }, h("h3", null, label),
        asMsg ? h("div", { class: "msgs" }, messageCard(typeof o === "string" ? { role: "assistant", content: o } : { role: "assistant", ...o })) : codeBlock(o)));
    }
    return out;
  }
  function runIO(t) {
    return h("div", null,
      h("div", { class: "detail-head" }, h("h2", null, "Run")),
      t.inputs !== null && t.inputs !== undefined ? h("div", { class: "block" }, h("h3", null, "Input"), codeBlock(t.inputs)) : null,
      t.output !== null && t.output !== undefined ? h("div", { class: "block" }, h("h3", null, "Output"), codeBlock(t.output)) : null,
      t.meta && Object.keys(t.meta).length ? h("div", { class: "block" }, h("h3", null, "Metadata"), codeBlock(t.meta)) : null);
  }

  // -- live updates --------------------------------------------------------------------------------------------
  function upsertRun(r) {
    const had = state.runs.get(r.id);
    if (!had) { state.fresh.add(r.id); setTimeout(() => state.fresh.delete(r.id), 1500); }
    state.runs.set(r.id, r);
    queueList();
    if (r.id === state.openId && state.trace && !state.trace.error_loading) {
      const wasRunning = state.trace.status === "running";
      Object.assign(state.trace, { ...r, spans: state.trace.spans });
      if (wasRunning && r.status !== "running") loadTrace(r.id); // its final, whole form
      else if (state.els) { fillStats(state.els.stats, state.trace); updateBadge(); }
    }
  }
  function updateBadge() {
    const old = state.els && state.els.head.querySelector(".row1 .badge");
    if (old) old.replaceWith(statusBadge(state.trace.status));
  }
  let treeQueued = false;
  function queueTree() {
    if (treeQueued) return;
    treeQueued = true;
    requestAnimationFrame(() => {
      treeQueued = false;
      if (state.trace && state.els) { renderTree(); fillStats(state.els.stats, state.trace); }
    });
  }
  function onSpans(d) {
    if (d.trace !== state.openId) return;
    if (!state.trace || !state.trace.spans) { state.pending.push(["spans", d]); return; }
    const byId = new Map(state.trace.spans.map((x) => [x.id, x]));
    let selectedChanged = false;
    for (const sp of d.spans) {
      const old = byId.get(sp.id);
      if (!old) { state.fresh.add(sp.id); setTimeout(() => state.fresh.delete(sp.id), 1500); }
      if (old && old.streamed !== undefined && sp.streamed === undefined) sp.streamed = old.streamed;
      byId.set(sp.id, sp);
      if (sp.id === state.selSpan) selectedChanged = true;
    }
    state.trace.spans = [...byId.values()];
    if (!state.selSpan && state.trace.spans.length) { state.selSpan = state.trace.spans[0].id; selectedChanged = true; }
    queueTree();
    if (selectedChanged) renderDetail();
  }
  function onDelta(d) {
    if (d.trace !== state.openId) return;
    if (!state.trace || !state.trace.spans) { state.pending.push(["delta", d]); return; }
    const sp = state.trace.spans.find((x) => x.id === d.span);
    if (!sp) return;
    sp.streamed = d.text;
    if (sp.id === state.selSpan && state.els) {
      const body = state.els.detail.querySelector(".caret");
      if (body) body.textContent = d.text;
      else renderDetail();
    }
  }
  function markStale() {
    state.stale = { graph: true, blame: true, failures: true, gates: true, issues: true };
    if (state.view === "issues") showIssues(state.issueId, true);
    else if (state.view === "graph") showGraph(true);
    else if (state.view === "blame") showBlame(true);
    else if (state.view === "failures") showFailures(true);
    else if (state.view === "gates") showGates(state.gateKey, true);
  }
  async function loadRuns() {
    const d = await api("/api/runs?limit=5000");
    state.runs = new Map(d.runs.map((r) => [r.id, r]));
    queueList();
    return d;
  }
  function setConn(st, text) {
    const el = document.getElementById("conn");
    el.dataset.state = st;
    el.querySelector(".conn-text").textContent = text;
    el.title = text;
  }
  let es = null;
  function connect() {
    es = new EventSource("/api/events");
    es.addEventListener("open", () => setConn("live", "Live"));
    es.addEventListener("error", () => setConn("down", "Reconnecting"));
    es.addEventListener("hello", () => { loadRuns().catch(() => {}); });
    es.addEventListener("run", (e) => upsertRun(JSON.parse(e.data)));
    es.addEventListener("spans", (e) => onSpans(JSON.parse(e.data)));
    es.addEventListener("delta", (e) => onDelta(JSON.parse(e.data)));
    es.addEventListener("analysis", () => markStale());
    es.addEventListener("reset", () => {
      loadRuns().catch(() => {});
      if (state.openId) loadTrace(state.openId);
      markStale();
    });
  }
  // running spans' clocks and bars move while nothing arrives
  setInterval(() => {
    if (state.view !== "runs" || !state.trace || state.trace.status !== "running" || document.hidden) return;
    queueTree();
    const sp = (state.trace.spans || []).find((x) => x.id === state.selSpan);
    if (sp && sp.status === "running" && state.els) {
      const b = state.els.detail.querySelector(".kv b");
      if (b) b.textContent = fmtMs(spanMs(sp, state.trace));
    }
  }, 250);
  setInterval(() => { if (state.view === "runs" && !document.hidden) queueList(); }, 30000); // "12s ago"

  // -- shared pieces for the analysis pages --------------------------------------------------------------------
  function emptyState(ic, title, text, extra) {
    return h("div", { class: "empty" }, h("div", { class: "ill" }, icon(ic)), h("h2", null, title), text ? h("p", null, text) : null, extra || null);
  }
  function liveHelp() {
    const base = state.info.live || location.origin;
    return h("div", null,
      h("p", null, "Send runs from fiden's SDK (every span as it starts and ends):"),
      h("pre", { class: "cmd" }, `FIDEN_LIVE=${base} python your_agent.py`),
      h("p", { style: { marginTop: "12px" } }, "or from any OpenTelemetry exporter:"),
      h("pre", { class: "cmd" }, `OTEL_EXPORTER_OTLP_ENDPOINT=${base}`));
  }
  function page(title, lede, ...body) {
    return h("div", { class: "page" }, h("div", { class: "page-inner" }, h("div", { class: "page-head" }, h("div", null, h("h1", null, title), lede ? h("p", { class: "lede" }, lede) : null)), body));
  }
  function barePage(...body) {
    return h("div", { class: "page" }, h("div", { class: "page-inner" }, body));
  }
  function loading(title) {
    put(main, page(title, null, h("div", { class: "card", style: { padding: "20px" } }, h("div", { class: "skeleton", style: { width: "30%" } }), h("div", { class: "skeleton" }), h("div", { class: "skeleton", style: { width: "80%" } }))));
  }
  async function cached(name, path, refresh) {
    if (!refresh && !state.stale[name] && state.cache[name]) return state.cache[name];
    const d = await api(path);
    state.cache[name] = d;
    state.stale[name] = false;
    return d;
  }
  function failPage(title, e) {
    put(main, page(title, null, emptyState("alert", "Could not load this view", String(e.message || e))));
  }

  // -- graph ---------------------------------------------------------------------------------------------------
  async function showGraph(refresh) {
    if (!state.cache.graph || refresh === undefined) loading("System graph");
    let g;
    try { g = await cached("graph", "/api/graph", refresh); } catch (e) { return failPage("System graph", e); }
    if (state.view !== "graph") return;
    const lede = "Components and how they call each other, from the recorded runs. The red bar is each component's share of the failing runs: of the runs that failed, how many went through it.";
    if (!g.nodes.length) {
      put(main, page("System graph", lede, emptyState("graph", "No component calls yet", "The graph is drawn from the stored runs' spans; record a few runs first.")));
      return;
    }
    if (!state.graphSel || !g.nodes.some((n) => n.id === state.graphSel)) {
      const top = [...g.nodes].sort((a, b) => (b.failure_share || 0) - (a.failure_share || 0))[0];
      state.graphSel = top.id;
    }
    const side = h("aside", { class: "card side", "aria-live": "polite" });
    const drawing = drawGraph(g, (id) => { state.graphSel = id; fillNode(side, g); highlight(); });
    const highlight = () => { for (const el of drawing.querySelectorAll(".gnode")) el.classList.toggle("sel", el.dataset.id === state.graphSel); };
    fillNode(side, g);
    highlight();
    const summary = h("div", { class: "stats", style: { margin: "0 0 12px" } },
      h("span", null, h("b", null, nf.format(g.nodes.length)), " components"),
      h("span", null, h("b", null, nf.format(g.runs)), " runs"),
      h("span", null, h("b", null, nf.format(g.failed)), " failed"),
      g.blame ? h("span", null, "blame attached") : h("span", null, "no blame.json: run ", h("span", { class: "mono" }, "fiden blame"), " to add each component's blame"));
    const table = nodeTable(g);
    put(main, page("System graph", lede, summary,
      h("div", { class: "graph-layout" },
        h("div", null, h("div", { class: "card graph-card" }, drawing),
          h("div", { class: "legend" }, h("span", null, h("i", { class: "l-call" }), "calls"), h("span", null, h("i", { class: "l-data" }), "data hand-off"), h("span", null, h("i", { class: "l-share" }), "share of failing runs through it"))),
        side),
      h("h2", { class: "sec" }, "Every component"), h("div", { class: "card table-wrap" }, table)));
  }
  function layoutGraph(g) {
    const W = 208, H = 70, GX = 72, GY = 18, PAD = 16;
    const calls = g.edges.filter((e) => e.kind === "call");
    const incoming = new Map(g.nodes.map((n) => [n.id, 0]));
    for (const e of calls) incoming.set(e.dst, (incoming.get(e.dst) || 0) + 1);
    const depth = new Map();
    const roots = g.nodes.filter((n) => !incoming.get(n.id)).map((n) => n.id);
    const queue = roots.length ? [...roots] : [g.nodes[0].id];
    for (const r of queue) depth.set(r, 0);
    const kids = new Map();
    for (const e of calls) { if (!kids.has(e.src)) kids.set(e.src, []); kids.get(e.src).push(e.dst); }
    for (let i = 0; i < queue.length; i++) {
      const id = queue[i];
      for (const k of kids.get(id) || []) {
        if (!depth.has(k)) { depth.set(k, depth.get(id) + 1); queue.push(k); }
      }
    }
    for (const n of g.nodes) if (!depth.has(n.id)) depth.set(n.id, 0);
    const cols = new Map();
    for (const n of g.nodes) { const d = depth.get(n.id); if (!cols.has(d)) cols.set(d, []); cols.get(d).push(n); }
    const pos = new Map();
    let maxRows = 0;
    for (const [d, list] of cols) {
      list.sort((a, b) => (a.order || 0) - (b.order || 0) || a.id.localeCompare(b.id));
      maxRows = Math.max(maxRows, list.length);
      list.forEach((n, i) => pos.set(n.id, { x: PAD + d * (W + GX), y: PAD + i * (H + GY), d }));
    }
    // centre each column against the tallest one
    for (const [, list] of cols) {
      const off = ((maxRows - list.length) * (H + GY)) / 2;
      for (const n of list) pos.get(n.id).y += off;
    }
    const width = PAD * 2 + cols.size * W + (cols.size - 1) * GX + 36; // room for same-column hand-offs
    const height = PAD * 2 + maxRows * H + (maxRows - 1) * GY;
    return { pos, W, H, width, height };
  }
  function drawGraph(g, onSelect) {
    const L = layoutGraph(g);
    const svg = s("svg", { width: L.width, height: L.height, viewBox: `0 0 ${L.width} ${L.height}`, role: "group", "aria-label": "System graph: components and their calls" });
    const edges = s("g", { "aria-hidden": "true" });
    for (const e of g.edges) {
      const a = L.pos.get(e.src), b = L.pos.get(e.dst);
      if (!a || !b) continue;
      let d;
      if (b.x === a.x) { // the same column: around its right side
        const x1 = a.x + L.W, y1 = a.y + L.H / 2, x2 = b.x + L.W, y2 = b.y + L.H / 2, bulge = x1 + 30;
        d = `M${x1},${y1} C${bulge},${y1} ${bulge},${y2} ${x2 + 2},${y2}`;
      } else if (b.x > a.x) {
        const x1 = a.x + L.W, y1 = a.y + L.H / 2, x2 = b.x, y2 = b.y + L.H / 2, mx = (x1 + x2) / 2;
        d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
      } else {
        const x1 = a.x + L.W / 2, y1 = a.y + L.H, x2 = b.x + L.W / 2, y2 = b.y + L.H;
        const dip = Math.max(y1, y2) + 26;
        d = `M${x1},${y1} C${x1},${dip} ${x2},${dip} ${x2},${y2}`;
      }
      const path = s("path", { d, class: `gedge${e.kind === "data" ? " data" : ""}`, "marker-end": "url(#arrow)" });
      path.appendChild(s("title", null, `${e.src} \u2192 ${e.dst}: ${e.kind}, ${e.count} over ${e.runs} runs`));
      edges.appendChild(path);
    }
    const defs = s("defs", null, s("marker", { id: "arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" },
      s("path", { d: "M0,0 L10,5 L0,10 z", style: "fill: var(--line-strong)" })));
    svg.append(defs, edges);
    for (const n of g.nodes) {
      const p = L.pos.get(n.id);
      const share = n.failure_share || 0;
      const name = n.name.length > 26 ? `${n.name.slice(0, 25)}\u2026` : n.name;
      const sub = [n.calls_per_run !== null ? `${n.calls_per_run}\u00d7/run` : null, n.error_rate ? `${pct(n.error_rate)} err` : null,
        n.latency_p50_s !== null ? `p50 ${fmtMs(n.latency_p50_s * 1000)}` : null].filter(Boolean).join(" \u00b7 ");
      const kindColor = { llm: "var(--k-llm)", tool: "var(--k-tool)", agent: "var(--k-agent)", retriever: "var(--k-ret)" }[n.kind] || "var(--k-comp)";
      const grp = s("g", {
        class: "gnode", transform: `translate(${p.x},${p.y})`, tabindex: "0", role: "button", "data-id": n.id,
        "aria-label": `${n.kind} ${n.name}: in ${pct(share)} of failing runs`,
      },
      s("title", null, n.id),
      s("rect", { class: "box", width: L.W, height: L.H, rx: 8 }),
      s("rect", { x: 0, y: 8, width: 3, height: L.H - 16, rx: 1.5, style: `fill: ${kindColor}` }),
      s("text", { class: "g-kind", x: 12, y: 18, style: `fill: ${kindColor}` }, n.kind),
      s("text", { class: "g-name", x: 12, y: 35 }, name),
      s("text", { class: "g-sub", x: 12, y: 50 }, sub || `${n.calls} calls`),
      s("rect", { class: "share-track", x: 12, y: 58, width: L.W - 64, height: 5, rx: 2.5 }),
      s("rect", { class: "share", x: 12, y: 58, width: Math.max(share ? 2 : 0, (L.W - 64) * share), height: 5, rx: 2.5 }),
      s("text", { class: "g-sub", x: L.W - 10, y: 63, "text-anchor": "end" }, n.failure_share === null ? "\u2013" : pct(share)));
      grp.addEventListener("click", () => onSelect(n.id));
      grp.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(n.id); } });
      svg.appendChild(grp);
    }
    return svg;
  }
  function fillNode(side, g) {
    const n = g.nodes.find((x) => x.id === state.graphSel);
    if (!n) { put(side, h("p", { class: "muted" }, "Select a component.")); return; }
    const rows = [
      ["Runs through it", nf.format(n.runs)],
      ["Calls", `${nf.format(n.calls)}${n.calls_per_run !== null ? ` (${n.calls_per_run}/run)` : ""}`],
      ["Errors", n.calls ? `${nf.format(n.errors)} (${pct(n.error_rate, 1)})` : "\u2013"],
      ["Pass rate of its runs", n.scored ? `${pct(n.pass_rate)} of ${nf.format(n.scored)}` : "unscored"],
      ["Failing runs through it", g.failed ? `${nf.format(n.failed_through)} of ${nf.format(g.failed)} (${pct(n.failure_share)})` : "none failed"],
      ["Latency p50 / p90", n.latency_p50_s !== null ? `${fmtMs(n.latency_p50_s * 1000)} / ${fmtMs(n.latency_p90_s * 1000)}` : "\u2013"],
    ];
    if (n.tokens) rows.push(["Tokens per run", fmtTok(Math.round(n.tokens_per_run || 0))]);
    if (n.cost_usd !== null && n.cost_usd !== undefined) rows.push(["Cost", fmtCost(n.cost_usd)]);
    if (n.replay && n.replay.fidelity !== null) rows.push(["Replay fidelity", pct(n.replay.fidelity)]);
    const blocks = [h("div", { style: { display: "flex", gap: "8px", alignItems: "center" } }, kindPill(n.kind), h("h3", null, n.name)),
      n.owner ? h("div", { class: "muted", style: { fontSize: "12.5px" } }, `in ${n.owner}`) : null,
      h("dl", { class: "facts" }, rows.map(([k, v]) => [h("dt", null, k), h("dd", null, v)]))];
    if (n.blame) {
      const b = n.blame;
      blocks.push(h("div", { class: "note" }, h("b", null, `Blame ${pct(b.rate)}`), ` (95% CI ${pct(b.ci ? b.ci[0] : null)}\u2013${pct(b.ci ? b.ci[1] : null)}, ${b.tried} swaps)`,
        b.chance ? ` \u00b7 re-run as is: ${pct(b.chance.rate)}` : "", h("br"), h("a", { href: "#/blame" }, "Blame by component")));
    }
    if (n.params) blocks.push(h("div", { class: "note" }, n.params.length ? `Tuned by ${n.params.join(", ")}` : "No parameter tunes it"));
    if (n.clusters && n.clusters.length) {
      blocks.push(h("h2", { class: "sec", style: { marginTop: "18px" } }, "Failure types through it"),
        h("ul", { style: { margin: 0, paddingLeft: "18px", fontSize: "13px" } }, n.clusters.map((c) => h("li", { style: { marginBottom: "4px" } },
          `${c.title || c.label} `, h("span", { class: "muted" }, `(${c.runs} of ${c.size} runs${c.about ? `, about it: ${c.about}` : ""})`)))));
    }
    put(side, ...blocks);
  }
  function nodeTable(g) {
    const nodes = [...g.nodes].sort((a, b) => (b.failure_share || 0) - (a.failure_share || 0) || b.calls - a.calls);
    return h("table", { class: "data" },
      h("thead", null, h("tr", null, ["Component", "Kind", "Runs", "Calls/run", "Errors", "Failing runs through it", "p50"].map((x, i) => h("th", { class: i >= 2 ? "r" : null, scope: "col" }, x)))),
      h("tbody", null, nodes.map((n) => h("tr", { class: "clickable", onclick: () => { state.graphSel = n.id; showGraph(false); window.scrollTo(0, 0); } },
        h("td", { class: "mono" }, n.name), h("td", null, kindPill(n.kind)), h("td", { class: "r" }, nf.format(n.runs)),
        h("td", { class: "r" }, n.calls_per_run ?? "\u2013"), h("td", { class: "r" }, n.calls ? pct(n.error_rate, 1) : "\u2013"),
        h("td", { class: "r" }, h("span", { class: "share-bar", "aria-hidden": "true" }, h("i", { style: { width: `${(n.failure_share || 0) * 100}%` } })), n.failure_share === null ? "\u2013" : `${pct(n.failure_share)} (${n.failed_through})`),
        h("td", { class: "r" }, n.latency_p50_s !== null ? fmtMs(n.latency_p50_s * 1000) : "\u2013")))));
  }

  // -- blame ---------------------------------------------------------------------------------------------------
  async function showBlame(refresh) {
    if (!state.cache.blame || refresh === undefined) loading("Blame");
    let b;
    try { b = await cached("blame", "/api/blame", refresh); } catch (e) { return failPage("Blame", e); }
    if (state.view !== "blame") return;
    const lede = "Which component caused the failures. Each failing run was re-run with one component swapped for a known-good version and everything else as it was; a component's blame is the share of failing runs its swap fixed. The grey band is the control: the same component re-run as it was, which fixes some runs by chance.";
    if (!b.available) {
      put(main, page("Blame", lede, emptyState("target", "No blame yet",
        b.path ? `fiden ui reads ${b.path}. Make it with:` : "Make a blame.json with:",
        h("pre", { class: "cmd" }, "fiden blame PROJECT --traces traces.jsonl --control"))));
      return;
    }
    const a = b.attribution || {};
    const ctx = b.context;
    const cards = h("div", { class: "cards3" },
      statCard(nf.format(b.failing), "failing runs considered"),
      statCard(a.runs ? nf.format(Object.values(a.only || {}).reduce((x, y) => x + y, 0)) : "\u2013", "fixed by one component alone"),
      statCard(a.runs ? nf.format(a.several || 0) : "\u2013", "fixed by any of several"),
      statCard(a.runs ? nf.format(a.shared || 0) : "\u2013", "no single swap fixed (shared blame)"));
    const rows = h("div", { class: "card" },
      h("div", { class: "scale-head", "aria-hidden": "true" }, h("span", null, "Component"), h("span", null, "Share of failing runs its swap fixed (95% CI)"), h("span", null, "What it costs")),
      h("div", { class: "blame-rows" }, b.components.map((c) => blameRow(c, ctx))));
    const notes = [];
    notes.push(h("div", { class: "note" }, h("b", null, "Reading it. "),
      "The dot is the rate, the bar its 95% interval (resampled over case groups, so it is wide when there are few). A component is to blame only where its interval sits clearly above the grey control band. ",
      ctx ? `Points: the pass rate a version of the component that is always right would add: its blame times the ${pct(ctx.fail_rate)} of runs that fail (${ctx.failed} of ${ctx.scored} scored runs). That takes the failing runs blame could try as standing for all of them and the failure rate as known, so the range shows the blame's uncertainty only.`
        : "Points are not shown: the runs blame was computed on are not all in this traces file, so their failure rate is unknown."));
    const skipped = Object.entries(b.skipped || {});
    if (skipped.length) notes.push(h("div", { class: "note" }, h("b", null, "Not tried. "), skipped.map(([k, v]) => `${v} \u00d7 ${k}`).join("; ")));
    if (b.cost && b.cost.planned !== undefined) notes.push(h("div", { class: "note" }, `${nf.format(b.cost.made || 0)} swap runs made, ${nf.format(b.cost.cached || 0)} from the cache. From ${b.path}, ${ago(b.at)}.`));
    put(main, page("Blame", lede, cards, h("h2", { class: "sec" }, "By component"), rows, notes));
  }
  function statCard(v, l) { return h("div", { class: "card stat-card" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l)); }
  function blameRow(c, ctx) {
    const r = c.rate, f = c.chance;
    const scale = h("div", { class: "scale", role: "img", "aria-label": r ? `${c.component}: ${pct(r.rate)} fixed, 95% CI ${pct(r.ci_low)} to ${pct(r.ci_high)}${f ? `; by chance ${pct(f.rate)}` : ""}` : `${c.component}: no swap scored` },
      h("div", { class: "axis" }));
    if (f) scale.appendChild(h("div", { class: "floor", title: `re-run as is: ${pct(f.rate)} (${pct(f.ci_low)}\u2013${pct(f.ci_high)})`, style: { left: `${f.ci_low * 100}%`, width: `max(3px, ${(f.ci_high - f.ci_low) * 100}%)` } }));
    if (r) {
      scale.appendChild(h("div", { class: "ci", style: { left: `${r.ci_low * 100}%`, width: `max(4px, ${(r.ci_high - r.ci_low) * 100}%)` } }));
      scale.appendChild(h("div", { class: "pt", style: { left: `${r.rate * 100}%` } }));
    }
    for (const x of [0, 0.5, 1]) scale.appendChild(h("span", { class: "tick", style: { left: `${x * 100}%` } }, pct(x)));
    const nums = h("div", { class: "bnums" });
    if (r) {
      nums.append(h("div", null, h("b", null, pct(r.rate)), ` fixed (${pct(r.ci_low)}\u2013${pct(r.ci_high)})`),
        h("div", null, f ? ["by chance ", h("b", null, pct(f.rate)), ` (${pct(f.ci_low)}\u2013${pct(f.ci_high)})`] : "no control re-run (--control)"));
      if (c.points) nums.append(h("div", null, "\u2248 ", h("b", null, `${c.points.mid.toFixed(1)} pts`), ` (${c.points.low.toFixed(1)}\u2013${c.points.high.toFixed(1)})`));
    } else nums.append(h("div", null, "no swap scored"));
    const src = r ? Object.entries(r.sources || {}).map(([k, v]) => `${k} ${v}`).join(", ") : "";
    return h("div", { class: "brow" }, h("div", null, h("div", { class: "cname" }, c.component), h("div", { class: "csub" }, r ? `${r.tried} failing runs swapped${src ? ` \u00b7 ${src}` : ""}` : "")), scale, nums);
  }

  // -- failure types ----------------------------------------------------------------------------------------
  async function showFailures(refresh) {
    if (!state.cache.failures || refresh === undefined) loading("Failure types");
    let d;
    try { d = await cached("failures", "/api/failures", refresh); } catch (e) { return failPage("Failure types", e); }
    if (state.view !== "failures") return;
    const lede = "The stored runs' failures, grouped by what they have in common: the error they hit, or the span pattern they share that passing runs lack. No model is asked; this is fiden clusters without --llm.";
    if (!d.clusters.length) {
      put(main, page("Failure types", lede, emptyState("layers", d.failed ? "No failure type" : "No failing runs", d.runs ? `${nf.format(d.runs)} runs stored, ${nf.format(d.failed)} failed.` : "No runs stored yet.")));
      return;
    }
    const summary = h("div", { class: "stats", style: { margin: "0 0 12px" } }, h("span", null, h("b", null, nf.format(d.failed)), ` failing of ${nf.format(d.runs)} runs`), h("span", null, h("b", null, nf.format(d.clusters.length)), " types"));
    put(main, page("Failure types", lede, summary, h("div", { class: "ftypes" }, d.clusters.map(ftypeCard))));
  }
  function ftypeCard(c) {
    const chips = [h("span", { class: "chip" }, c.error_class || "failure")];
    if (c.cause) chips.push(h("span", { class: "chip cause" }, c.cause));
    const prod = c.production || {};
    if (prod.users) chips.push(h("span", { class: "chip", title: "Distinct end users these failures reached" }, `${nf.format(prod.users)} user${prod.users === 1 ? "" : "s"} affected`));
    const releases = Object.entries(prod.releases || {});
    if (releases.length) chips.push(h("span", { class: "chip subtle", title: "The builds these failures ran on, most first" }, `on ${releases.slice(0, 2).map(([r, n]) => `${r} (${n})`).join(", ")}${releases.length > 2 ? "\u2026" : ""}`));
    if (c.cases && c.cases.length) chips.push(h("span", { class: "chip subtle" }, `${c.cases.length} case${c.cases.length === 1 ? "" : "s"}: ${c.cases.slice(0, 4).join(", ")}${c.cases.length > 4 ? "\u2026" : ""}`));
    const runs = (c.traces || []).slice(0, 3);
    return h("article", { class: "card ftype" }, h("div", { class: "fhead" },
      h("div", { class: "fcount" }, h("b", null, nf.format(c.size)), h("span", null, c.share !== null ? `${pct(c.share)} of failures` : "runs")),
      h("div", { class: "fmain" },
        h("div", { class: "flabel" }, c.title || c.label),
        c.description ? h("div", { class: "fdesc" }, c.description) : null,
        h("div", { class: "frow" }, chips),
        c.example && c.example !== c.label ? h("div", { class: "fex" }, c.example) : null,
        c.evidence && c.evidence.length ? h("ul", { class: "fev" }, c.evidence.slice(0, 4).map((e) => h("li", null, e))) : null,
        runs.length ? h("div", { class: "frow" }, h("span", { class: "muted", style: { fontSize: "12.5px" } }, "Runs:"),
          runs.map((id) => h("a", { class: "linkish", href: `#/runs/${encodeURIComponent(id)}` }, id.length > 14 ? `${id.slice(0, 12)}\u2026` : id))) : null)));
  }

  // -- issues ---------------------------------------------------------------------------------------------------
  const SEV = {
    critical: { label: "Critical", icon: "alert" },
    high: { label: "High", icon: "alert" },
    medium: { label: "Medium", icon: "minus" },
    low: { label: "Low", icon: "minus" },
  };
  const ISSUE_STATUS = { open: "Open", acknowledged: "Acknowledged", resolved: "Resolved", regressed: "Regressed", ignored: "Ignored" };
  const ISSUE_FILTERS = [["active", "Active"], ["resolved", "Resolved"], ["ignored", "Ignored"], ["all", "All"]];
  const ACTIVE = new Set(["open", "acknowledged", "regressed"]);
  const TREND = { new: "New", rising: "Rising", steady: "Steady", falling: "Falling", quiet: "Quiet", resolved: "Resolved" };
  function sevBadge(sev) {
    const m = SEV[sev] || SEV.low;
    return h("span", { class: `badge sev sev-${sev}` }, icon(m.icon), m.label);
  }
  function issueStatus(st, verified) {
    return h("span", { class: `istatus is-${st}`, title: st === "resolved" && verified ? "Resolved, and the monitor has confirmed it" : null },
      ISSUE_STATUS[st] || st, st === "resolved" && verified ? h("span", { class: "sr" }, " (confirmed by the monitor)") : null,
      st === "resolved" && verified ? icon("check") : null);
  }
  function ci(ci, digits = 1) {
    if (!ci || ci[0] === null || ci[0] === undefined) return "";
    return `[${(ci[0] * 100).toFixed(digits)}, ${(ci[1] * 100).toFixed(digits)}]`;
  }
  function levelText(v) {
    if (v === null || v === undefined) return "";
    const miss = 1 - v;
    if (miss < 1e-6) return ">99.9999%";
    const digits = Math.max(0, Math.min(6, Math.ceil(-Math.log10(miss)) - 1));
    return `${(100 * (1 - miss)).toFixed(digits)}%`;
  }
  function confidenceText(c) {
    if (!c || !c.state) return { main: "–", sub: "" };
    if (c.state === "measured") return { main: `${pct(c.precision)} real`, sub: `${ci(c.ci, 0)} \u00b7 ${c.labels} labels`, title: `${pct(c.precision)} of its failures are real to people, 95% interval ${ci(c.ci, 0)}, from ${c.labels} labeled failures ${c.scope === "issue" ? "of this issue" : "of any issue (the judge's overall precision)"}` };
    if (c.state === "exact") return { main: "Exact", sub: "crashes are recorded" };
    return { main: "Uncalibrated", sub: "no human labels yet" };
  }
  function trimSeries(series) {
    const s = series || [];
    const first = s.findIndex((d) => d.runs > 0);
    return first < 0 ? [] : s.slice(first);
  }
  function sparkline(series, sev) {
    const ser = trimSeries(series).slice(-30);
    const w = 96, hgt = 26;
    if (ser.length < 2) return h("span", { class: "spark-none muted" }, "–");
    const max = Math.max(1, ...ser.map((d) => d.events));
    const step = w / (ser.length - 1);
    const pts = ser.map((d, i) => [i * step, hgt - 2 - (d.events / max) * (hgt - 4)]);
    const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
    const area = `${line} L${w} ${hgt} L0 ${hgt} Z`;
    const total = ser.reduce((a, d) => a + d.events, 0);
    const last = pts[pts.length - 1];
    return s("svg", { class: `spark sev-line-${sev}`, viewBox: `0 0 ${w} ${hgt}`, width: w, height: hgt, role: "img",
      "aria-label": `${total} failing runs over the last ${ser.length} days, at most ${max} a day` },
    s("path", { class: "spark-area", d: area }), s("path", { class: "spark-line", d: line }),
    s("circle", { class: "spark-dot", cx: last[0].toFixed(1), cy: last[1].toFixed(1), r: 2.2 }));
  }
  async function showIssues(id, refresh) {
    state.issueId = id || null;
    if (id) return showIssue(id, refresh);
    if (!state.cache.issues || refresh === undefined) loading("Issues");
    let d;
    try { d = await cached("issues", "/api/issues", refresh); } catch (e) { return failPage("Issues", e); }
    if (state.view !== "issues" || state.issueId) return;
    const lede = "What to fix first in production: the failure types and drift alarms fiden monitor follows, each with its share of runs (and 95% interval), the users it reached, how often its failures are real to people, and the deploy its rate rose at.";
    if (!d.issues.length) {
      put(main, page("Issues", lede, emptyState("inbox", d.error ? "The inbox could not be read" : "No issues yet", d.error || "fiden monitor finds them in production traffic, and each monitor run updates this inbox:",
        d.error ? null : h("pre", { class: "cmd" }, "fiden monitor PROJECT --traces traces.jsonl"))));
      return;
    }
    const counts = { active: 0, resolved: 0, ignored: 0, all: d.issues.length };
    const bySev = {};
    for (const i of d.issues) {
      if (ACTIVE.has(i.status)) { counts.active += 1; bySev[i.severity] = (bySev[i.severity] || 0) + 1; }
      else counts[i.status] = (counts[i.status] || 0) + 1;
    }
    if (!counts[state.issueFilter]) state.issueFilter = counts.active ? "active" : "all";
    const rows = d.issues.filter((i) => state.issueFilter === "all" || (state.issueFilter === "active" ? ACTIVE.has(i.status) : i.status === state.issueFilter));
    const summary = h("div", { class: "isum" },
      h("div", { class: "isum-sev", role: "list", "aria-label": "Active issues by severity" }, ["critical", "high", "medium", "low"].map((sv) =>
        h("div", { class: `isum-item sev-${sv}${bySev[sv] ? "" : " zero"}`, role: "listitem" }, h("b", null, nf.format(bySev[sv] || 0)), h("span", null, SEV[sv].label)))),
      h("div", { class: "isum-meta muted" }, d.source && d.source.runs ? `${nf.format(d.source.runs)} scored runs · ` : "", d.updated_at ? h("span", { title: stamp(d.updated_at) }, `updated ${ago(d.updated_at)}`) : null));
    const seg = h("div", { class: "seg", role: "group", "aria-label": "Which issues" }, ISSUE_FILTERS.map(([k, label]) =>
      h("button", { type: "button", "aria-pressed": String(state.issueFilter === k), onclick: () => { state.issueFilter = k; showIssues(null, false); } }, label, h("span", { class: "n" }, nf.format(counts[k] || 0)))));
    const head = h("div", { class: "irow ihead", "aria-hidden": "true" }, h("span", null, "Issue"), h("span", { class: "r" }, "Share of runs"),
      h("span", { class: "r" }, "Users"), h("span", null, "Trend"), h("span", null, "Caused by"), h("span", null, "Confidence"));
    const list = h("ul", { class: "ilist", "aria-label": "Issues" }, rows.map(issueRow));
    if (!rows.length) list.appendChild(h("li", { class: "placeholder" }, "No issue here."));
    put(main, page("Issues", lede, h("div", { class: "itools" }, summary, seg), h("div", { class: "card ibox" }, head, list),
      h("p", { class: "muted ifoot" }, "Share of runs: the recent window's failing runs over its scored runs, with an exact 95% interval. Alarms come from the monitor's drift test: at most 5% chance of any false alarm per epoch, however often it looks. A deploy is named only when its before/after test passes: at most 5% chance per issue and week of naming one the rate did not rise at.")));
  }
  function causedChip(cb) {
    if (!cb || !cb.state) return h("span", { class: "muted" }, "–");
    if (cb.state === "named") return h("span", { class: "chip cause", title: `the rate rose at ${cb.release}${cb.previous ? ` (from ${cb.previous})` : ""}, adjusted p ${Number(cb.p_adjusted).toPrecision(2)}` }, icon("rocket"), cb.release);
    if (cb.state === "none") return h("span", { class: "muted small" }, "no deploy");
    if (cb.state === "unknown") return h("span", { class: "muted small", title: "its runs carry no deploy, commit or version" }, "unknown");
    return h("span", { class: "muted small" }, "not tested");
  }
  function issueRow(i) {
    const conf = confidenceText(i.confidence);
    const rate = i.runs ? pct(i.rate, 1) : "–";
    const meta = [h("span", { class: "mono" }, i.id), issueStatus(i.status, i.verified)];
    if (i.trend && i.trend !== "steady" && i.trend !== "resolved") meta.push(h("span", { class: `trend t-${i.trend}` }, TREND[i.trend] || i.trend));
    for (const t of (i.tags || []).slice(0, 3)) meta.push(h("span", { class: "chip subtle" }, t));
    meta.push(h("span", { class: "muted", title: stamp(i.last_seen) }, i.last_seen ? `last seen ${ago(i.last_seen)}` : "never seen"));
    const label = `${SEV[i.severity] ? SEV[i.severity].label : i.severity} issue ${i.id}: ${i.title}. ${rate} of runs, ${i.users ?? "unknown"} users affected.`;
    return h("li", null, h("a", { class: `irow sev-edge-${i.severity}${ACTIVE.has(i.status) ? "" : " inactive"}`, href: `#/issues/${encodeURIComponent(i.id)}`, "aria-label": label },
      h("span", { class: "imain" }, h("span", { class: "ititle" }, sevBadge(i.severity), h("span", { class: "itext" }, i.title)), h("span", { class: "imeta" }, meta)),
      h("span", { class: "icell c-rate r num" }, h("span", { class: "ilabel" }, "Share of runs"), h("b", null, rate), h("span", { class: "isub" }, i.runs ? ci(i.rate_ci) : "no runs")),
      h("span", { class: "icell c-users r num" }, h("span", { class: "ilabel" }, "Users"), h("b", null, i.users === null || i.users === undefined ? "\u2013" : nf.format(i.users))),
      h("span", { class: "icell c-spark" }, h("span", { class: "ilabel" }, "Trend"), sparkline(i.series, i.severity)),
      h("span", { class: "icell c-cause" }, h("span", { class: "ilabel" }, "Caused by"), causedChip(i.caused_by)),
      h("span", { class: "icell c-conf" }, h("span", { class: "ilabel" }, "Confidence"), h("b", { class: i.confidence && i.confidence.state === "uncalibrated" ? "uncal" : null, title: conf.title || null }, conf.main), h("span", { class: "isub", title: conf.title || null }, conf.sub))));
  }
  const ACTIONS_FOR = {
    open: [["ack", "Acknowledge"], ["resolve", "Resolve"], ["ignore", "Ignore"]],
    regressed: [["ack", "Acknowledge"], ["resolve", "Resolve"], ["ignore", "Ignore"]],
    acknowledged: [["resolve", "Resolve"], ["ignore", "Ignore"], ["reopen", "Reopen"]],
    resolved: [["reopen", "Reopen"], ["ignore", "Ignore"]],
    ignored: [["reopen", "Reopen"], ["resolve", "Resolve"]],
  };
  async function showIssue(id, refresh) {
    const backLink = h("a", { class: "btn ghost iback", href: "#/issues" }, icon("back"), "All issues");
    if (refresh === undefined) put(main, barePage(backLink, h("div", { class: "card", style: { padding: "20px" } }, h("div", { class: "skeleton", style: { width: "40%" } }), h("div", { class: "skeleton" }))));
    let d;
    try { d = await api(`/api/issues/${encodeURIComponent(id)}`); } catch (e) {
      if (state.view === "issues" && state.issueId === id) put(main, barePage(backLink, emptyState("alert", "Could not load this issue", String(e.message || e))));
      return;
    }
    if (state.view !== "issues" || state.issueId !== id) return;
    document.title = `${d.id} ${d.title} · fiden ui`;
    put(main, issuePage(d, backLink));
  }
  function issuePage(d, backLink) {
    const st = d.stats || {}, det = d.detection || {}, cb = d.caused_by || {}, conf = d.confidence || {}, bl = d.blame || {};
    const note = h("input", { type: "text", class: "inote", placeholder: "Note (optional)", "aria-label": "Note for the change, kept in its history", maxlength: "500", autocomplete: "off" });
    const busy = (on) => { for (const b of actions.querySelectorAll("button")) b.disabled = on; };
    const act = async (action, label) => {
      busy(true);
      try {
        const r = await fetch(`/api/issues/${encodeURIComponent(d.id)}`, { method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify({ action, note: note.value.trim() }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
        toast(`${d.id} ${{ ack: "acknowledged", resolve: "resolved", ignore: "ignored", reopen: "reopened" }[action]}`);
        state.stale.issues = true;
        showIssue(d.id, true);
      } catch (e) {
        toast(`Could not change ${d.id}: ${e.message || e}`);
        busy(false);
      }
    };
    const actions = h("div", { class: "iactions" }, d.writable ? [note, ...(ACTIONS_FOR[d.status] || []).map(([a, label], k) =>
      h("button", { type: "button", class: `btn${k === 0 ? " primary" : ""}`, onclick: () => act(a, label) }, label))] :
      h("span", { class: "muted small" }, "Read only: change it with fiden issues ack | resolve | ignore | reopen"));
    const meta = [h("span", { class: "mono" }, d.id), issueStatus(d.status, d.verified), ...(d.tags_all || []).map((t) => h("span", { class: "chip subtle" }, t))];
    const header = h("div", { class: "ihero" },
      h("div", { class: "ihero-top" }, sevBadge(d.severity), h("div", { class: "imeta" }, meta)),
      h("h1", null, d.title), d.description ? h("p", { class: "lede" }, d.description) : null,
      (d.severity_reasons || []).length ? h("p", { class: "ireasons" }, h("b", null, `${SEV[d.severity] ? SEV[d.severity].label : d.severity}: `), d.severity_reasons.join("; ")) : null,
      actions);
    const tiles = h("div", { class: "cards3 itiles" },
      tile(st.runs ? pct(st.rate, 1) : "\u2013", "of runs", st.runs ? [`${nf.format(st.events)} of ${nf.format(st.runs)} scored runs in ${st.window_days} days`, `95% interval ${ci(st.rate_ci)}`] : ["no scored run in the window"]),
      tile(st.users === null || st.users === undefined ? "\u2013" : nf.format(st.users), "users affected", st.users_seen ? [`${pct(st.user_share, 1)} of the ${nf.format(st.users_seen)} users seen, 95% ${ci(st.user_share_ci)}`, "at least: the monitor scores a sample"] : ["no user ids on its runs"]),
      tile(TREND[st.trend] || st.trend || "\u2013", "trend", [`first seen ${d.first_seen ? ago(d.first_seen) : "never"}`, `last seen ${d.last_seen ? ago(d.last_seen) : "never"}`]),
      tile(confidenceText(conf).main, "confidence", conf.state === "measured" ? [`95% interval ${ci(conf.ci, 0)}`, `${conf.labels} labels, ${conf.scope === "issue" ? "this issue's" : "judge-wide"}`] : [confidenceText(conf).sub]));
    const chart = usersChart(st.series, cb);
    const panels = h("div", { class: "ipanels" }, detectionPanel(det), causedPanel(cb), confidencePanel(conf), blamePanel(bl));
    const examples = (d.examples || []).length ? h("div", { class: "card iex" }, h("ul", { class: "iexlist" }, d.examples.map((e) => h("li", null,
      h("a", { href: `#/runs/${encodeURIComponent(e.trace_id)}`, class: "iexrow" },
        h("span", { class: "iex-top" }, h("span", { class: "mono" }, e.trace_id), e.release ? h("span", { class: "chip subtle" }, e.release) : null,
          h("span", { class: "muted", title: stamp(e.at) }, ago(e.at))),
        e.input ? h("span", { class: "iex-q" }, e.input) : null,
        e.detail ? h("span", { class: "iex-d" }, e.detail) : null))))) : h("p", { class: "muted" }, "No run in the store.");
    const hist = h("ol", { class: "ihist" }, [...(d.history || [])].reverse().map((x) => h("li", null,
      h("span", { class: `hdot is-${x.status}`, "aria-hidden": "true" }),
      h("div", null, h("div", null, h("b", null, ISSUE_STATUS[x.status] || x.status), x.from && x.from !== x.status ? h("span", { class: "muted" }, ` from ${(ISSUE_STATUS[x.from] || x.from).toLowerCase()}`) : null, h("span", { class: "muted" }, ` · ${x.by}`)),
        x.note ? h("div", { class: "hnote" }, x.note) : null, h("div", { class: "muted small", title: stamp(x.at) }, stamp(x.at))))));
    return barePage(backLink, header, tiles,
      h("h2", { class: "sec" }, "Users affected per day"), h("div", { class: "card ichart" }, chart),
      h("h2", { class: "sec" }, "Evidence"), panels,
      h("div", { class: "two icols" }, h("div", null, h("h2", { class: "sec" }, "Example runs"), examples), h("div", null, h("h2", { class: "sec" }, "History"), h("div", { class: "card ihist-card" }, hist))));
  }
  function tile(v, l, sub) {
    return h("div", { class: "card stat-card" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l), (sub || []).map((x) => h("div", { class: "sub" }, x)));
  }
  function usersChart(series, cb) {
    const ser = trimSeries(series);
    if (!ser.length) return h("p", { class: "muted", style: { padding: "16px", margin: 0 } }, "No scored traffic yet.");
    const useUsers = ser.some((x) => x.users !== null && x.users !== undefined);
    const val = (x) => (useUsers ? x.users || 0 : x.events);
    const max = Math.max(1, ...ser.map(val));
    const nice = max <= 4 ? Math.max(2, Math.ceil(max / 2) * 2) : Math.ceil(max / 10) * 10 >= max * 1.5 ? Math.ceil(max / 4) * 4 : Math.ceil(max / 10) * 10;
    const W = 720, H = 180, L = 34, B = 24, T = 10;
    const bw = (W - L) / ser.length;
    const y = (v) => T + (H - T - B) * (1 - v / nice);
    const svg = s("svg", { class: "ubars", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
      "aria-label": `${useUsers ? "Users affected" : "Failing runs"} per day over ${ser.length} days, at most ${max} a day` });
    for (const g of [0, nice / 2, nice]) {
      svg.appendChild(s("line", { class: "grid", x1: L, x2: W, y1: y(g), y2: y(g) }));
    }
    const deployDay = cb && cb.state === "named" && cb.at ? new Date(cb.at * 1000).toISOString().slice(0, 10) : null;
    ser.forEach((x, i) => {
      const v = val(x);
      const bx = L + i * bw + bw * 0.18;
      if (x.day === deployDay) {
        svg.appendChild(s("line", { class: "deploy", x1: L + i * bw, x2: L + i * bw, y1: T - 4, y2: H - B }));
      }
      const bar = s("rect", { class: v ? "bar" : "bar zero", x: bx.toFixed(1), y: y(v).toFixed(1), width: (bw * 0.64).toFixed(1), height: Math.max(v ? 1.5 : 0, H - B - y(v)).toFixed(1), rx: 2 });
      bar.appendChild(s("title", null, `${x.day}: ${useUsers ? `${v} users, ` : ""}${x.events} failing of ${x.runs} runs`));
      svg.appendChild(bar);
    });
    const wrap = h("div", { class: "ubars-wrap" });
    const plot = h("div", { class: "ubars-plot" });
    const yl = h("div", { class: "ubars-y", "aria-hidden": "true" }, [nice, nice / 2, 0].map((g) => h("span", { style: { top: `${(y(g) / H) * 100}%` } }, nf.format(g))));
    const every = Math.ceil(ser.length / (window.innerWidth < 600 ? 4 : 8));
    const xl = h("div", { class: "ubars-x", "aria-hidden": "true" }, ser.map((x, i) => (i % every === 0 || i === ser.length - 1) && !(i !== ser.length - 1 && ser.length - 1 - i < every / 2) ? h("span", { style: { left: `${((L + (i + 0.5) * bw) / W) * 100}%` } }, new Date(`${x.day}T12:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric" })) : null));
    plot.append(yl, svg);
    if (deployDay) {
      const i = ser.findIndex((x) => x.day === deployDay);
      if (i >= 0) plot.appendChild(h("span", { class: "ubars-deploy", style: { left: `${((L + i * bw) / W) * 100}%` } }, icon("rocket"), cb.release));
    }
    wrap.append(plot, xl);
    const table = h("table", { class: "sr" }, h("caption", null, `${useUsers ? "Users affected" : "Failing runs"} per day`), h("tbody", null, ser.map((x) => h("tr", null, h("td", null, x.day), h("td", null, String(val(x)))))));
    return h("div", null, wrap, table, h("div", { class: "ulegend muted small" }, h("span", { class: "lgi" }, h("span", { class: "lg bar" }), useUsers ? "distinct users with a failing run that day" : "failing runs that day"),
      deployDay ? h("span", { class: "lgi" }, h("span", { class: "lg deploy" }), `${cb.release} deployed`) : null));
  }
  function panel(title, ic, state_, ...body) {
    return h("section", { class: `card ipanel${state_ ? ` p-${state_}` : ""}` }, h("h3", null, icon(ic), title), ...body);
  }
  function rateBar(label, side, max) {
    const r = side && side.rate !== null && side.rate !== undefined ? side.rate : null;
    const x = (v) => `${Math.min(100, (v / max) * 100)}%`;
    return h("div", { class: "rbar" }, h("div", { class: "rbar-l" }, h("span", { class: "mono" }, label), h("span", { class: "num" }, side ? `${side.x}/${side.n}` : "")),
      h("div", { class: "rbar-t", role: "img", "aria-label": `${label}: ${pct(r, 1)}, 95% interval ${ci(side && side.ci)}` },
        side && side.ci ? h("div", { class: "rbar-ci", style: { left: x(side.ci[0]), width: `calc(${x(side.ci[1])} - ${x(side.ci[0])})` } }) : null,
        r !== null ? h("div", { class: "rbar-pt", style: { left: x(r) } }) : null),
      h("div", { class: "rbar-v num" }, h("b", null, pct(r, 1)), h("span", { class: "muted" }, ` ${ci(side && side.ci)}`)));
  }
  function detectionPanel(det) {
    if (!det.alarm) {
      return panel("Detection", "activity", "quiet", h("p", { class: "pmain" }, det.status === "improved" ? "Its rate is back below the reference" : "No drift alarm"),
        det.resolved_at ? h("p", { class: "psub" }, `The alarm cleared ${ago(det.resolved_at)}.`) : null,
        det.false_alarms ? h("p", { class: "pfine" }, `Drift test: ${det.false_alarms}.`) : null);
    }
    const ref = det.reference || {}, rec = det.recent || {};
    return panel("Detection", "activity", "alarm", h("p", { class: "pmain" }, `${det.kind === "new" ? "A new failure" : "A spike"}: the drift test alarmed ${ago(det.raised_at)}`),
      h("div", { class: "kv" }, h("span", null, "reference ", h("b", null, pct(ref.rate, 1))), h("span", null, "recent ", h("b", null, pct(rec.rate, 1))),
        det.delta_ci ? h("span", null, "change ", h("b", null, `${signed(det.delta_ci[0] * 100)} to ${signed(det.delta_ci[1] * 100)} pts`), ` at ${levelText(det.ci_level)}`) : null),
      det.false_alarms ? h("p", { class: "pfine" }, `${det.false_alarms}.`) : null);
  }
  function causedPanel(cb) {
    if (cb.state !== "named") {
      const text = { none: "No deploy is associated with it", unknown: "Unknown: its runs carry no deploy, commit or version", untested: "Not tested yet" }[cb.state] || "Not tested yet";
      return panel("Caused by", "rocket", "quiet", h("p", { class: "pmain" }, text), cb.note ? h("p", { class: "psub" }, cb.note) : null,
        cb.closest ? h("p", { class: "psub" }, `Closest: ${cb.closest.release}, adjusted p ${Number(cb.closest.p_adjusted ?? 1).toPrecision(2)} (named at 0.05 or below).`) : null,
        cb.statement ? h("p", { class: "pfine" }, `${cb.statement}.`) : null);
    }
    const before = cb.before || {}, after = cb.after || {};
    const max = Math.max(0.02, (before.ci || [0, 0])[1], (after.ci || [0, 0])[1]) * 1.1;
    const commit = cb.commit && cb.commit !== cb.release ? String(cb.commit).slice(0, 12) : null;
    return panel("Caused by", "rocket", "named",
      h("p", { class: "pmain" }, "Deploy ", h("b", { class: "mono" }, cb.release), commit ? [" · commit ", cb.link ? h("a", { href: cb.link, target: "_blank", rel: "noreferrer noopener", class: "mono" }, commit) : h("span", { class: "mono" }, commit)] : null, cb.dirty ? " (dirty)" : ""),
      h("div", { class: "rbars" }, rateBar(cb.previous || "before", before, max), rateBar(cb.release, after, max)),
      h("div", { class: "kv" }, h("span", null, "adjusted p ", h("b", null, Number(cb.p_adjusted).toPrecision(2))), h("span", null, cb.test || ""), cb.stage === "early" ? h("span", null, "window still filling") : null),
      cb.statement ? h("p", { class: "pfine" }, `${cb.statement}. Association, not proof: fiden blame replays the runs to check.`) : null);
  }
  function confidencePanel(c) {
    if (c.state === "measured") {
      const lo = c.ci[0], hi = c.ci[1];
      return panel("Confidence", "target", "measured",
        h("p", { class: "pmain" }, h("b", null, pct(c.precision)), ` of its failures are real to people (95% ${ci(c.ci, 0)})`),
        h("div", { class: "rbar-t solo", role: "img", "aria-label": `precision ${pct(c.precision)}, 95% interval ${ci(c.ci, 0)}` },
          h("div", { class: "rbar-ci", style: { left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` } }), h("div", { class: "rbar-pt", style: { left: `${c.precision * 100}%` } })),
        h("p", { class: "psub" }, c.note || ""));
    }
    if (c.state === "exact") return panel("Confidence", "target", "measured", h("p", { class: "pmain" }, "Exact"), h("p", { class: "psub" }, c.note || "Crashes are recorded, not judged."));
    return panel("Confidence", "target", "quiet", h("p", { class: "pmain" }, "Uncalibrated"), h("p", { class: "psub" }, "No labeled run to measure how often the judge's failures are real. Label a random sample:"),
      h("pre", { class: "cmd" }, "fiden judge label --queue"));
  }
  function blamePanel(b) {
    if (b.state === "found") {
      return panel("Blame", "graph", "named", h("p", { class: "pmain" }, "Component ", h("b", { class: "mono" }, b.component)),
        h("p", { class: "psub" }, `${b.note}: ${pct(b.rate)} ${ci(b.ci, 0)}${b.chance ? `, against ${pct(b.chance.rate)} ${ci(b.chance.ci, 0)} by rerunning alone` : ""}.`));
    }
    return panel("Blame", "graph", "quiet", h("p", { class: "pmain" }, b.state === "shared" ? "No single component" : "Not computed"), h("p", { class: "psub" }, b.note || ""),
      b.command ? h("pre", { class: "cmd" }, b.command) : null);
  }

  // -- gates ------------------------------------------------------------------------------------------------
  const VERDICT_ICON = { ACCEPTED: "check", REJECTED: "x", INCONCLUSIVE: "help", INSUFFICIENT_EVIDENCE: "minus" };
  const VERDICT_TEXT = {
    ACCEPTED: "The candidate is better on the held-out test cases, with every check passing.",
    REJECTED: "The candidate is not accepted: a check failed, or it was shown worse.",
    INCONCLUSIVE: "Not shown better or worse: the evidence does not settle it yet.",
    INSUFFICIENT_EVIDENCE: "No change could have been accepted on this test split: it needs more cases the base fails.",
  };
  function verdictBadge(v) { return h("span", { class: `badge v-${v}` }, icon(VERDICT_ICON[v] || "help"), (v || "?").replace("_", " ")); }
  async function showGates(key, refresh) {
    if (!state.cache.gates || refresh === undefined) loading("Gates");
    let d;
    try { d = await cached("gates", "/api/gates", refresh); } catch (e) { return failPage("Gates", e); }
    if (state.view !== "gates") return;
    const lede = "Gate verdicts: whether a change is better on held-out test cases, with the interval it was decided on and the cases that got worse.";
    if (!d.gates.length) {
      put(main, page("Gates", lede, emptyState("gate", "No gate yet", "fiden ui finds gate.json files near here, and the gates in the work dir's history. Run one with:",
        h("pre", { class: "cmd" }, "fiden gate PROJECT --candidate candidate.json --out gate"))));
      return;
    }
    const sel = key && d.gates.some((g) => g.key === key) ? key : d.gates[0].key;
    state.gateKey = sel;
    const list = h("ul", { class: "gate-list", "aria-label": "Gates" }, d.gates.map((g) => h("li", null, h("button", {
      type: "button", class: "gate-item", "aria-current": String(g.key === sel), onclick: () => go(`#/gates/${encodeURIComponent(g.key)}`),
    }, h("span", { class: "gi-top" }, verdictBadge(g.verdict), h("span", { class: "gi-sub" }, ago(g.at))),
    h("span", { class: "gi-change" }, changeText(g.change) || g.path || "change"),
    h("span", { class: "gi-sub" }, g.delta !== null && g.delta !== undefined ? `\u0394 ${signed(g.delta * 100)} pts${g.groups ? ` over ${g.groups} groups` : ""}${g.source === "history" ? " \u00b7 history" : ""}` : g.source === "history" ? "from the history" : "")))));
    const body = h("div", { class: "card" }, h("div", { class: "gate-body" }, h("div", { class: "skeleton", style: { width: "50%" } }), h("div", { class: "skeleton" })));
    put(main, page("Gates", lede, h("div", { class: "gates" }, h("div", { class: "card" }, list), body)));
    try {
      const g = await api(`/api/gates/${encodeURIComponent(sel)}`);
      if (state.view === "gates" && state.gateKey === sel) put(body, gateDetail(g));
    } catch (e) {
      put(body, emptyState("alert", "Could not load this gate", String(e.message || e)));
    }
  }
  function changeText(change) {
    const e = Object.entries(change || {});
    return e.map(([k, v]) => `${k}: ${fmtVal(Array.isArray(v) && v.length === 2 ? v[1] : v)}`).join(", ");
  }
  function fmtVal(v) { return typeof v === "string" ? (v.length > 60 ? `${v.slice(0, 57)}\u2026` : v) : JSON.stringify(v); }
  function gateDetail(g) {
    const v = g.verdict;
    let p = g.primary || (g.delta !== undefined ? { delta: g.delta, ci_low: g.ci && g.ci[0], ci_high: g.ci && g.ci[1], n: g.groups, baseline: g.base_mean, candidate: g.cand_mean } : null);
    // paired-v2 decides on its permutation test's one-sided bounds: show those, not the bootstrap CI
    const decided = g.perm && g.perm.low !== undefined && g.perm.low !== null;
    if (p && decided) p = { ...p, ci_low: g.perm.low, ci_high: g.perm.high };
    const kids = [h("div", { class: `verdict v-${v}` }, h("div", { class: "vicon", "aria-hidden": "true" }, icon(VERDICT_ICON[v] || "help")),
      h("div", null, h("div", { class: "vtitle" }, (v || "").replace("_", " ")), h("div", { class: "vsub" }, VERDICT_TEXT[v] || "")))];
    const body = h("div", { class: "gate-body" });
    if (p && p.delta !== null && p.delta !== undefined) body.append(h("h2", { class: "sec", style: { marginTop: "4px" } }, `Test ${g.measure || "score"}: candidate minus base`), intervalChart(p), h("p", { class: "muted", style: { fontSize: "12.5px", margin: "2px 0 8px" } },
      decided ? `Dot: the difference in points. Bar: the one-sided ${Math.round((1 - (g.perm.alpha || 0.05)) * 100)}% bounds of the permutation test the verdict was decided on. Accepted needs the lower bound above 0 (and every check passing).`
        : "Dot: the difference in points. Bar: its 95% bootstrap interval over case groups."), h("div", { class: "stats" },
      p.baseline !== undefined && p.baseline !== null ? h("span", null, "base ", h("b", null, p.baseline.toFixed(3)), " \u2192 candidate ", h("b", null, p.candidate.toFixed(3))) : null,
      p.n ? h("span", null, h("b", null, nf.format(p.n)), " case groups") : null,
      p.wins !== undefined ? h("span", null, h("b", null, p.wins), " better, ", h("b", null, p.losses), " worse") : null,
      g.perm && g.perm.p !== undefined ? h("span", null, "permutation p ", h("b", null, Number(g.perm.p).toFixed(3))) : null));
    const change = Object.entries(g.change || {});
    if (change.length) {
      body.append(h("h2", { class: "sec" }, "The change"), h("div", { class: "table-wrap" }, h("table", { class: "data" }, h("thead", null, h("tr", null, h("th", { scope: "col" }, "Setting"), h("th", { scope: "col" }, "Base"), h("th", { scope: "col" }, "Candidate"))),
        h("tbody", null, change.map(([k, val]) => h("tr", null, h("td", { class: "mono" }, k), h("td", { class: "mono" }, fmtVal(Array.isArray(val) ? val[0] : "")), h("td", { class: "mono" }, fmtVal(Array.isArray(val) ? val[1] : val))))))));
    }
    if (g.checks && g.checks.length) {
      body.append(h("h2", { class: "sec" }, "Checks"), h("ul", { class: "checks" }, g.checks.map((c) => h("li", null, h("span", { class: `pf ${c.passed ? "pass" : "fail"}` }, c.passed ? "PASS" : "FAIL"),
        h("div", null, h("div", { class: "cn" }, c.name), c.detail ? h("div", { class: "cd" }, c.detail) : null)))));
    }
    const settle = (g.settle && g.settle.lines) || [];
    if (settle.length || (g.settle && g.settle.next_step)) {
      body.append(h("h2", { class: "sec" }, "What would settle it"), h("ul", { style: { margin: 0, paddingLeft: "18px", fontSize: "13px", color: "var(--ink-2)" } },
        settle.map((x) => h("li", { style: { marginBottom: "4px" } }, x))));
    }
    if (g.cases && g.cases.length) body.append(caseTable(g));
    if (g.source === "history") body.append(h("div", { class: "note" }, "From the work dir's history, which keeps the verdict and its checks. The per-case detail is in the gate's --out directory: pass it with fiden ui --gate DIR."));
    if (g.path) body.append(h("p", { class: "muted", style: { fontSize: "12px", marginTop: "16px" } }, `From ${g.path}${g.at ? `, ${ago(g.at)}` : ""}`));
    return h("div", null, ...kids, body);
  }
  function intervalChart(p) {
    const lo = Math.min(-0.05, p.ci_low ?? p.delta, p.delta) , hi = Math.max(0.05, p.ci_high ?? p.delta, p.delta);
    const pad = (hi - lo) * 0.12;
    const a = lo - pad, b = hi + pad;
    const x = (v) => `${((v - a) / (b - a)) * 100}%`;
    const el = h("div", { class: "interval", role: "img", "aria-label": `difference ${signed(p.delta * 100)} points, 95% interval ${signed((p.ci_low ?? 0) * 100)} to ${signed((p.ci_high ?? 0) * 100)}` },
      h("div", { class: "axis" }), h("div", { class: "zero", style: { left: x(0) } }));
    if (p.ci_low !== null && p.ci_low !== undefined) el.appendChild(h("div", { class: "ci", style: { left: x(p.ci_low), width: `max(4px, calc(${x(p.ci_high)} - ${x(p.ci_low)}))` } }));
    el.appendChild(h("div", { class: "pt", style: { left: x(p.delta) } }));
    el.appendChild(h("span", { class: "tick", style: { left: x(0) } }, "0"));
    if (p.ci_low !== null && p.ci_low !== undefined && Math.abs(p.ci_low) > (b - a) * 0.06) el.appendChild(h("span", { class: "tick", style: { left: x(p.ci_low) } }, signed(p.ci_low * 100)));
    if (p.ci_high !== null && p.ci_high !== undefined) el.appendChild(h("span", { class: "tick", style: { left: x(p.ci_high) } }, signed(p.ci_high * 100)));
    el.appendChild(h("span", { class: "tick", style: { left: x(p.delta), top: "-6px", fontWeight: 650, color: "var(--ink)" } }, `${signed(p.delta * 100)} pts`));
    return el;
  }
  const KLASS = { regression: "worse", improvement: "better", tradeoff: "trade-off", same: "same", not_run: "not run", unscored: "unscored" };
  function caseTable(g) {
    const counts = {};
    for (const c of g.cases) counts[c.klass] = (counts[c.klass] || 0) + 1;
    const filters = [["regression", "Worse"], ["improvement", "Better"], ["tradeoff", "Trade-offs"], ["all", "All"]];
    if (state.caseFilter !== "all" && !counts[state.caseFilter]) state.caseFilter = counts.regression ? "regression" : counts.improvement ? "improvement" : "all";
    const wrap = h("div");
    const draw = () => {
      const rows = g.cases.filter((c) => state.caseFilter === "all" || c.klass === state.caseFilter);
      const seg = h("div", { class: "seg", role: "group", "aria-label": "Which cases" }, filters.map(([k, label]) => h("button", { type: "button", "aria-pressed": String(state.caseFilter === k), onclick: () => { state.caseFilter = k; draw(); } },
        `${label} ${k === "all" ? g.cases.length : counts[k] || 0}`)));
      const side = (x) => (x && x.trials ? `${x.passed}/${x.scored || x.trials}${x.score !== null && x.score !== undefined && !x.binary ? ` \u00b7 ${x.score.toFixed(2)}` : ""}` : "\u2013");
      const table = h("table", { class: "data" }, h("thead", null, h("tr", null, ["Case", "Result", "Base passed", "Candidate passed", "\u0394 score", "\u0394 latency"].map((x, i) => h("th", { class: i >= 2 ? "r" : null, scope: "col" }, x)))),
        h("tbody", null, rows.slice(0, 300).map((c) => h("tr", { title: c.input || "" }, h("td", { class: "mono" }, c.case), h("td", null, h("span", { class: `klass ${c.klass}` }, KLASS[c.klass] || c.klass)),
          h("td", { class: "r" }, side(c.base)), h("td", { class: "r" }, side(c.candidate)), h("td", { class: "r" }, c.score_delta === null ? "\u2013" : signed(c.score_delta, 2)),
          h("td", { class: "r" }, c.latency_delta === null || c.latency_delta === undefined ? "\u2013" : `${c.latency_delta > 0 ? "+" : c.latency_delta < 0 ? "\u2212" : ""}${fmtMs(Math.abs(c.latency_delta) * 1000)}`)))));
      put(wrap, h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px", flexWrap: "wrap", margin: "26px 0 10px" } },
        h("h2", { class: "sec", style: { margin: 0 } }, "Cases"), seg), rows.length ? h("div", { class: "table-wrap card", style: { boxShadow: "none" } }, table) : h("p", { class: "muted" }, "No case in this group."));
    };
    draw();
    return wrap;
  }

  // -- keyboard -------------------------------------------------------------------------------------------------
  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "/" && !typing) {
      e.preventDefault();
      if (state.view !== "runs") go("#/runs");
      listEls?.input.focus();
    } else if (!typing && /^[1-6]$/.test(e.key)) {
      go(`#/${VIEWS[Number(e.key) - 1]}`);
    } else if (e.key === "Escape" && !typing && state.view === "runs" && state.openId) {
      const id = state.openId;
      go("#/runs");
      listEls?.list.querySelector(`.run[data-id="${CSS.escape(id)}"]`)?.focus();
    }
  });

  // -- start ----------------------------------------------------------------------------------------------------
  (async () => {
    try {
      state.info = await api("/api/info");
      const p = state.info.privacy || {};
      const chip = document.getElementById("privacy");
      if ((p.pii && p.pii.length) || (p.patterns && p.patterns.length)) {
        put(chip, icon("shield"), "Redacted");
        chip.title = `Shown with the [privacy] filter on: ${[...(p.pii || []), ...(p.patterns || [])].join(", ")}${p.hidden_keys && p.hidden_keys.length ? `; hidden keys: ${p.hidden_keys.join(", ")}` : ""}`;
        chip.hidden = false;
      }
    } catch { /* the page still works */ }
    route();
    connect();
  })();
})();
