/**
 * End to end, against the real Python fiden: traces sent by this SDK land in `fiden collect`'s file
 * and read back with Python's own `Trace.from_dict`; `fiden ui` shows a run live while it runs, its
 * spans and streamed text included; and both of fiden's HTTP clients, the `http` project template
 * and `fd.http_agent`, run an agent served by `fiden/server`.
 */
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import * as fd from "../src/index.js";
import { serve } from "../src/server.js";
import { fiden, freePort, type Proc, python, READ_TRACES, tempDir, until } from "./python.js";

type Row = { name: string; kind: string; parent: string | null; id: string; model: string | null; usage: unknown; error: string | null; error_type: string | null; finish_reason: string | null; tools: unknown; component: string | null };
type Read = { trace_id: string; name: string; error: string | null; case_id: string | null; meta: Record<string, unknown>; outcome: Record<string, unknown>; spans: Row[] };

const readTraces = async (file: string) => (await python(READ_TRACES, { TRACES: file })) as Read[];

afterEach(async () => {
  fd.disableLive();
  await fd.shutdown();
});

const lookup = fd.tool(async function lookup_order(id: string) {
  if (id === "missing") throw new Error("no such order");
  return { id, status: "shipped" };
});

const answer = fd.llm(async function answer(question: string) {
  fd.setAttrs({ model: "gpt-4o", provider: "openai", usage: { input_tokens: 120, output_tokens: 30, cache_read_input_tokens: 100 }, finishReason: "stop" });
  fd.setTools([{ type: "function", function: { name: "lookup_order", description: "find an order", parameters: { type: "object" } } }]);
  return `about ${question}: shipped`;
});

async function supportAgent(question: string, order: string) {
  await lookup(order).catch(() => undefined);
  return answer(question);
}

describe("fiden collect", () => {
  let collect: Proc;
  let dir: string;
  beforeAll(async () => {
    dir = tempDir();
    const port = await freePort();
    collect = await fiden(["collect", "--port", String(port), "--out", join(dir, "traces.jsonl"), "--grace", "0.2"], port, "/v1/traces");
  });
  afterAll(async () => {
    await collect?.stop();
  });

  it("stores what the SDK sends, as Python reads it back", async () => {
    fd.init({ endpoint: collect.url, release: { commit: "c0ffee1", branch: "main", deploy: "dpl_1" }, environment: "production", service: "support-api", flushOnExit: false, logLevel: "warn" });
    const ids: string[] = [];
    await fd.trace("support", { inputs: { question: "where is 42?" }, user: "alice@example.com", session: "conv-1", flags: { new_ranker: true }, tags: ["beta"], properties: { plan: "pro" }, caseId: "case-42" }, async (t) => {
      ids.push(t.traceId);
      await supportAgent("where is 42?", "42");
    });
    await fd.trace("support", { inputs: { question: "and 43?" }, session: "conv-1" }, async (t) => {
      ids.push(t.traceId);
      await supportAgent("and 43?", "missing");
      fd.feedback("thumbs", false);
    });
    await fd.flush();
    const file = join(dir, "traces.jsonl");
    const traces = await until("both traces in the file", async () => {
      if (!existsSync(file)) return undefined;
      const lines = readFileSync(file, "utf8").trim().split("\n").filter(Boolean);
      return lines.length >= 2 ? readTraces(file) : undefined;
    });
    const byId = new Map(traces.map((t) => [t.trace_id, t]));
    const first = byId.get(ids[0]!)!;
    expect(first.name).toBe("support");
    // the trace's root is the run itself: its spans are the tool and the model call
    expect(first.spans.map((s) => [s.kind, s.name, s.parent])).toEqual([
      ["tool", "lookup_order", null],
      ["llm", "answer", null],
    ]);
    const llm = first.spans[1]!;
    expect(llm.model).toBe("gpt-4o");
    expect(llm.finish_reason).toBe("stop");
    expect(JSON.stringify(llm.usage)).toContain("120");
    expect(first.meta["session"]).toBe("conv-1");
    expect(first.meta["service"]).toBe("support-api");
    expect(first.case_id).toBe("case-42");
    expect(first.meta["tags"]).toEqual(["beta"]);
    expect(first.meta["properties"]).toEqual({ plan: "pro" });
    const second = byId.get(ids[1]!)!;
    const tool = second.spans.find((s) => s.kind === "tool")!;
    expect(tool.error).toContain("no such order");
    expect((second.outcome["feedback"] as Record<string, number>)["thumbs"]).toBe(0);
    const hasProduction = await python("import importlib.util, json; print(json.dumps(importlib.util.find_spec('fiden.tracing.production') is not None))");
    if (hasProduction) {
      // a fiden with production context (meta.production): the SDK's user id is hashed once, as Python's
      const production = first.meta["production"] as Record<string, unknown>;
      expect(production).toMatchObject({ user: fd.hashUser("alice@example.com"), user_id: "hashed", session: "conv-1", environment: "production", commit: "c0ffee1", branch: "main", deploy: "dpl_1", flags: { new_ranker: "true" } });
      expect(llm.tools).toBeTruthy();
    }
  });

  it("the native JSONL file reads back the same way", async () => {
    const file = join(dir, "native.jsonl");
    fd.init({ endpoint: false, tracesFile: file, release: null, flushOnExit: false, logLevel: "warn" });
    await fd.trace("support", { inputs: { question: "q" }, caseId: "case-1" }, () => supportAgent("q", "1"));
    await fd.flush();
    const [t] = await until("the file", async () => (existsSync(file) ? readTraces(file) : undefined));
    expect(t!.case_id).toBe("case-1");
    expect(t!.spans.map((s) => s.kind)).toEqual(["tool", "llm"]);
  });
});

describe("fiden ui, live", () => {
  let ui: Proc;
  beforeAll(async () => {
    const dir = tempDir();
    const port = await freePort();
    ui = await fiden(["ui", "--port", String(port), "--no-browser", "--traces", join(dir, "ui.jsonl"), "--grace", "0.2"], port);
  });
  afterAll(async () => {
    await ui?.stop();
  });

  it("shows a run while it runs: spans as they start and end, and streamed text", async () => {
    process.env["FIDEN_LIVE"] = ui.url;
    const { resetLive } = await import("../src/live.js");
    resetLive();
    fd.init({ endpoint: ui.url, release: null, flushOnExit: false, logLevel: "warn" }); // fiden ui collects OTLP too
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const streaming = fd.llm(async function stream_reply() {
      fd.setAttrs({ model: "gpt-4o" });
      fd.streamText("Your order ");
      fd.streamText("has shipped");
      await gate; // the run is held open while the page is checked
      return "Your order has shipped";
    });
    let id = "";
    const run = fd.trace("live-support", { inputs: { question: "where is 42?" } }, async (t) => {
      id = t.traceId;
      await lookup("42");
      return streaming();
    });
    const get = async (path: string) => {
      const r = await fetch(ui.url + path);
      return r.ok ? ((await r.json()) as Record<string, unknown>) : undefined;
    };
    const running = await until("the run, running, in fiden ui", async () => {
      const d = await get(`/api/runs/${id}`);
      const spans = (d?.["spans"] ?? []) as Array<Record<string, unknown>>;
      const s = spans.find((x) => x["name"] === "stream_reply");
      return s && s["streamed"] ? { d: d!, spans, s } : undefined;
    });
    expect(running.d["status"]).toBe("running");
    expect(running.s["status"]).toBe("running");
    expect(running.s["streamed"]).toBe("Your order has shipped");
    const tool = running.spans.find((x) => x["name"] === "lookup_order")!;
    expect(tool["status"]).toBe("ok");
    expect(tool["kind"]).toBe("tool");
    const rows = (await get("/api/runs"))!["runs"] as Array<Record<string, unknown>>;
    expect(rows.find((r) => r["id"] === id)?.["status"]).toBe("running");

    release();
    await run;
    await fd.flush();
    const done = await until("the run, finished", async () => {
      const d = await get(`/api/runs/${id}`);
      return d && d["status"] !== "running" ? d : undefined;
    });
    expect(done["status"]).toBe("unscored"); // finished, not failed: nothing scored it
    const spans = done["spans"] as Array<Record<string, unknown>>;
    expect(spans.map((s) => s["name"])).toEqual(["lookup_order", "stream_reply"]);
    expect(spans[1]!["output"]).toBe("Your order has shipped");
    const all = ((await get("/api/runs"))!["runs"] as Array<Record<string, unknown>>).filter((r) => r["id"] === id);
    expect(all).toHaveLength(1); // the live run and the stored trace are one run
    delete process.env["FIDEN_LIVE"];
  });
});

describe("the http project template", () => {
  it("runs an agent served by fiden/server, and records its steps", async () => {
    const secret = ["e2e", Date.now().toString(36), Math.random().toString(36).slice(2)].join("-");
    const server = await serve(async (input, config) => `${String(config["greeting"])} ${await supportAgent(String(input["question"]), String(input["order"]))}`, { port: 0, secret });
    const dir = tempDir();
    try {
      writeFileSync(join(dir, "agent_config.json"), JSON.stringify({ instructions: "help", model: "gpt-4o", greeting: "Hi!" }));
      mkdirSync(join(dir, "fiden"));
      const code = `
import json, sys, importlib.util
from pathlib import Path
from fiden.templates import render
import fiden as fd
d = Path(${JSON.stringify(dir)})
(d / "project.py").write_text(render("http", "ts-agent"))
spec = importlib.util.spec_from_file_location("project", d / "project.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with fd.trace("eval", {"question": "where is 42?", "order": "missing"}) as t:
    out = m.build(m.BASE)(question="where is 42?", order="missing")
print(json.dumps({"output": out, "steps": [{"name": s.name, "kind": s.kind, "error": s.error, "inputs": s.inputs} for s in t.spans]}, default=str))
`;
      const res = (await python(code, { AGENT_URL: server.url, FIDEN_TEST_SECRET: secret })) as { output: string; steps: Array<Record<string, unknown>> };
      expect(res.output).toBe("Hi! about where is 42?: shipped");
      expect(res.steps).toHaveLength(1);
      expect(res.steps[0]).toMatchObject({ name: "lookup_order", kind: "tool" });
      expect(String(res.steps[0]!["error"])).toContain("no such order");
    } finally {
      await server.close();
    }
  });
});

describe("fd.http_agent", () => {
  it("runs an agent served by fiden/server over GET /health and POST /replay", async () => {
    const secret = ["e2e", Date.now().toString(36), Math.random().toString(36).slice(2)].join("-");
    const server = await serve(async (input, config) => `${String(config["greeting"])} ${await supportAgent(String(input["question"]), String(input["order"]))}`, { port: 0, secret, name: "support-agent" });
    try {
      const code = `
import json
import fiden as fd
build = fd.http_agent(${JSON.stringify(server.origin)})
with fd.trace("eval", {"question": "where is 42?", "order": "missing"}) as t:
    out = build({"instructions": "help", "greeting": "Hi!"})(question="where is 42?", order="missing")
print(json.dumps({"output": out, "health": build.health, "steps": [{"name": s.name, "kind": s.kind, "error": s.error} for s in t.spans]}, default=str))
`;
      const res = (await python(code, { FIDEN_TEST_SECRET: secret })) as { output: string; health: Record<string, unknown>; steps: Array<Record<string, unknown>> };
      expect(res.health).toMatchObject({ ok: true, eventName: "support-agent" });
      expect(res.output).toBe("Hi! about where is 42?: shipped");
      expect(res.steps).toHaveLength(1);
      expect(res.steps[0]).toMatchObject({ name: "lookup_order", kind: "tool" });
      expect(String(res.steps[0]!["error"])).toContain("no such order");
    } finally {
      await server.close();
    }
  });
});
