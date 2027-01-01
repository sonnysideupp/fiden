import { afterEach, describe, expect, it } from "vitest";
import * as fd from "../src/index.js";
import { setup, tick } from "./helpers.js";

afterEach(async () => {
  await fd.shutdown();
});

const spansOf = (d: Record<string, unknown>) => d["spans"] as Array<Record<string, unknown>>;

describe("trace", () => {
  it("does not warn that fiden is not initialized after init({ endpoint: false })", async () => {
    const warned: string[] = [];
    const logger = { debug() {}, info() {}, warn: (m: string) => warned.push(m), error: (m: string) => warned.push(m) };
    fd.init({ endpoint: false, release: null, flushOnExit: false, logger });
    await fd.trace("in memory", async () => "ok");
    expect(warned).toEqual([]);
  });

  it("records nested spans with Python's trace shape", async () => {
    const mem = setup();
    const search = fd.retriever(async function search(query: string, k: number) {
      return [`doc about ${query}`].slice(0, k);
    });
    const answer = fd.llm(async (docs: string[]) => {
      fd.setAttrs({ model: "gpt-x", usage: { prompt_tokens: 12, completion_tokens: 3 }, finishReason: "stop" });
      return `answer from ${docs.length} docs`;
    }, { name: "answer" });
    const out = await fd.trace("support", { inputs: { question: "refunds?" }, session: "c-1", caseId: "case-7" }, async () => {
      const docs = await search("refunds", 2);
      return answer(docs);
    });
    expect(out).toBe("answer from 1 docs");
    const [d] = mem.dicts();
    expect(d).toBeDefined();
    expect(d!["name"]).toBe("support");
    expect(d!["inputs"]).toEqual({ __dict__: { question: "refunds?" } });
    expect(d!["output"]).toBe("answer from 1 docs");
    expect(d!["case_id"]).toBe("case-7");
    const spans = spansOf(d!);
    expect(spans.map((s) => [s["name"], s["kind"], s["parent_id"]])).toEqual([
      ["search", "retriever", null],
      ["answer", "llm", null],
    ]);
    expect(spans[0]!["inputs"]).toEqual({ __dict__: { query: "refunds", k: 2 } });
    expect(spans[1]!["usage"]).toEqual({ __dict__: { input_tokens: 12, output_tokens: 3 } });
    expect(spans[1]!["model"]).toBe("gpt-x");
    expect(spans[1]!["finish_reason"]).toBe("stop");
    expect((d!["meta"] as Record<string, unknown>)["session"]).toBe("c-1");
  });

  it("keeps context across awaits, timers and concurrent traces", async () => {
    const mem = setup();
    const step = fd.tool(async function step(n: number) {
      await new Promise((r) => setTimeout(r, 5 * (3 - n)));
      return fd.currentTrace()?.name;
    });
    const names = await Promise.all(
      [0, 1, 2].map((i) => fd.trace(`run-${i}`, async () => [await step(i), await step(i)])),
    );
    expect(names).toEqual([["run-0", "run-0"], ["run-1", "run-1"], ["run-2", "run-2"]]);
    expect(mem.traces).toHaveLength(3);
    for (const t of mem.traces) expect(t.spans).toHaveLength(3);
  });

  it("records errors and rethrows them unchanged", async () => {
    const mem = setup();
    class RateLimitError extends Error {}
    const call = fd.llm(async () => {
      throw new RateLimitError("slow down");
    }, { name: "model" });
    const err = await fd.trace("run", () => call()).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RateLimitError);
    const [d] = mem.dicts();
    const [span] = spansOf(d!);
    expect(span!["error"]).toBe("RateLimitError: slow down");
    expect(span!["error_type"]).toBe("RateLimitError");
    expect(d!["error"]).toBe("RateLimitError: slow down");
    expect((d!["outcome"] as Record<string, unknown>)["passed"]).toBe(false);
  });

  it("traces sync functions, generators and async generators", async () => {
    const mem = setup();
    const add = fd.tool((a: number, b: number) => a + b, { name: "add" });
    const gen = fd.component(function* count() {
      yield 1;
      yield 2;
    });
    const agen = fd.component(async function* tokens() {
      yield "a";
      yield "b";
    });
    await fd.trace("run", async () => {
      expect(add(1, 2)).toBe(3);
      expect([...gen()]).toEqual([1, 2]);
      const got: string[] = [];
      for await (const t of agen()) got.push(t);
      expect(got).toEqual(["a", "b"]);
    });
    const spans = spansOf(mem.dicts()[0]!);
    expect(spans.map((s) => s["name"])).toEqual(["add", "count", "tokens"]);
    expect(spans[0]!["output"]).toBe(3);
    expect(JSON.stringify(spans[1]!["output"])).toContain("2");
    expect(JSON.stringify(spans[2]!["output"])).toContain("b");
    expect(spans.every((s) => typeof s["end"] === "number")).toBe(true);
  });

  it("samples whole traces and never records outside one", async () => {
    const mem = setup({ sampleRate: 0 });
    const t = fd.tool(() => 1, { name: "t" });
    expect(t()).toBe(1); // outside any trace: nothing recorded
    fd.trace("run", () => t());
    expect(mem.traces).toHaveLength(0);
  });

  it("decorates class methods (TC39 decorators)", async () => {
    const mem = setup();
    class Agent {
      constructor(private readonly prefix: string) {}
      @fd.tool
      lookup(id: string) {
        return `${this.prefix}${id}`;
      }
    }
    const a = new Agent("order-");
    expect(fd.trace("run", () => a.lookup("42"))).toBe("order-42");
    const [span] = spansOf(mem.dicts()[0]!);
    expect(span!["name"]).toBe("Agent.lookup");
    expect(span!["inputs"]).toEqual({ __dict__: { id: "42" } });
  });

  it("feedback lands on the trace, during or just after it", async () => {
    const mem = setup();
    let id = "";
    fd.trace("run", (t) => {
      id = t.traceId;
      fd.feedback("thumbs", true);
    });
    const d = mem.dicts()[0]!;
    expect((d["outcome"] as Record<string, Record<string, unknown>>)["feedback"]!["thumbs"]).toBe(1);
    expect(id).toMatch(/^[0-9a-f]{32}$/);
  });

  it("production context: hashed user, flags, tools", async () => {
    const mem = setup();
    fd.trace("run", { user: "alice@example.com", flags: { new_ranker: true, variant: "b" } }, () => {
      fd.setFeatureFlag("beta");
      fd.record("llm", "model", { inputs: { q: 1 }, output: "x" });
    });
    const meta = mem.dicts()[0]!["meta"] as Record<string, Record<string, unknown>>;
    expect(meta["production"]!["user"]).toBe(fd.hashUser("alice@example.com"));
    expect(meta["production"]!["user_id"]).toBe("hashed");
    expect(meta["production"]!["flags"]).toEqual({ new_ranker: "true", variant: "b", beta: "true" });
  });

  it("never throws into the host when an exporter fails", async () => {
    setup({
      exporters: [
        {
          onSpanEnd() {
            throw new Error("boom");
          },
          onTraceEnd() {
            throw new Error("boom");
          },
        },
      ],
    });
    await expect(fd.trace("run", async () => 5)).resolves.toBe(5);
    await tick();
  });
});
