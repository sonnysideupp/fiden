import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import * as fd from "../src/index.js";
import { liveUrl, resetLive } from "../src/live.js";
import { setup } from "./helpers.js";

let server: Server;
let url = "";
const events: Array<Record<string, unknown>> = [];

beforeAll(async () => {
  server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      expect(req.url).toBe("/v1/live");
      expect(req.headers["content-type"]).toBe("application/json");
      const doc = JSON.parse(Buffer.concat(chunks).toString()) as { events: Array<Record<string, unknown>> };
      events.push(...doc.events);
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ accepted: doc.events.length }));
    });
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => new Promise<void>((r) => server.close(() => r())));

afterEach(async () => {
  fd.disableLive();
  resetLive();
  events.length = 0;
  delete process.env["FIDEN_LIVE"];
  await fd.shutdown();
});

describe("live tracing", () => {
  it("accepts only http on this machine, as Python does", () => {
    expect(liveUrl("http://127.0.0.1:4318/")).toBe("http://127.0.0.1:4318");
    expect(liveUrl("http://localhost:4318/v1/live")).toBe("http://localhost:4318");
    expect(() => liveUrl("http://example.com:4318")).toThrow(/not this machine/);
    expect(() => liveUrl("https://127.0.0.1:4318")).toThrow(/http:\/\//);
  });

  it("sends the trace, each span as it starts and ends, streamed text, and the end (FIDEN_LIVE)", async () => {
    process.env["FIDEN_LIVE"] = url;
    resetLive();
    setup();
    const model = fd.llm(async function model(q: string) {
      for (const chunk of ["Hel", "lo"]) fd.streamText(chunk);
      return `${q}!`;
    });
    let id = "";
    await fd.trace("run", { inputs: { q: "hi" } }, async (t) => {
      id = t.traceId;
      await model("hi");
    });
    await fd.flush();
    const types = events.map((e) => e["type"]);
    expect(types).toEqual(["trace", "span", "delta", "delta", "span", "end"]);
    expect(events.every((e) => (e["trace_id"] ?? (e["trace"] as Record<string, unknown>)["trace_id"]) === id)).toBe(true);
    const head = events[0]!["trace"] as Record<string, unknown>;
    expect(head).toMatchObject({ trace_id: id, name: "run", inputs: { __dict__: { q: "hi" } } });
    const started = events[1]!["span"] as Record<string, unknown>;
    const ended = events[4]!["span"] as Record<string, unknown>;
    expect(started["span_id"]).toBe(ended["span_id"]);
    expect(started["kind"]).toBe("llm");
    expect(started["output"]).toBeNull();
    expect(ended["output"]).toBe("hi!");
    expect(events[2]).toMatchObject({ span_id: started["span_id"], text: "Hel" });
    expect((events[5]!["trace"] as Record<string, unknown>)["output"]).toBeNull();
  });

  it("drops events, never fails the run, when fiden ui is not there", async () => {
    const sender = fd.enableLive("http://127.0.0.1:9");
    setup();
    expect(fd.trace("run", () => fd.record("tool", "t", { output: 1 }))).toBeDefined();
    await fd.flush({ timeoutMs: 3000 });
    expect(sender.sent).toBe(0);
    expect(sender.dropped).toBeGreaterThan(0);
  });

  it("sends nothing without FIDEN_LIVE", async () => {
    resetLive();
    setup();
    fd.trace("run", () => 1);
    await fd.flush();
    expect(events).toHaveLength(0);
  });
});
