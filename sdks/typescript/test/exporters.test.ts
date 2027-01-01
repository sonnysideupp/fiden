import { afterEach, describe, expect, it, vi } from "vitest";
import { gunzipSync } from "node:zlib";
import * as fd from "../src/index.js";
import { setup } from "./helpers.js";

afterEach(async () => {
  await fd.shutdown();
  vi.useRealTimers();
});

type Call = { url: string; body: Record<string, unknown>; headers: Record<string, string> };

function fakeFetch(statuses: Array<number | Error>, headers: Record<string, string> = {}) {
  const calls: Call[] = [];
  const fn = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    const h = Object.fromEntries(Object.entries((init?.headers ?? {}) as Record<string, string>).map(([k, v]) => [k.toLowerCase(), v]));
    let raw = init?.body as string | Uint8Array;
    if (h["content-encoding"] === "gzip") raw = gunzipSync(raw).toString();
    calls.push({ url: String(url), body: JSON.parse(String(raw)) as Record<string, unknown>, headers: h });
    const s = statuses.shift() ?? 200;
    if (s instanceof Error) throw s;
    return new Response(s === 200 ? "{}" : "no", { status: s, headers });
  });
  return { fn: fn as unknown as typeof fetch, calls };
}

function otlpSpans(c: Call) {
  const rs = (c.body["resourceSpans"] as Array<{ resource: { attributes: Array<{ key: string }> }; scopeSpans: Array<{ spans: Array<Record<string, unknown>> }> }>)[0]!;
  return { resource: rs.resource, spans: rs.scopeSpans.flatMap((s) => s.spans) };
}

describe("OTLP exporter", () => {
  it("sends OTLP/JSON to /v1/traces with fiden's attributes", async () => {
    const f = fakeFetch([200]);
    fd.init({ endpoint: "http://127.0.0.1:9", fetch: f.fn, release: null, flushOnExit: false, logLevel: "silent", service: "svc" });
    fd.trace("run", { session: "s1", user: "u1" }, () => fd.record("tool", "lookup", { inputs: { id: 1 }, output: "ok" }));
    await fd.flush();
    expect(f.calls).toHaveLength(1);
    expect(f.calls[0]!.url).toBe("http://127.0.0.1:9/v1/traces");
    const { spans, resource } = otlpSpans(f.calls[0]!);
    expect(resource.attributes.map((a) => a.key)).toContain("service.name");
    const root = spans.find((s) => !s["parentSpanId"])!;
    const keys = (root["attributes"] as Array<{ key: string }>).map((a) => a.key);
    expect(keys).toEqual(expect.arrayContaining(["fiden.kind", "session.id", "user.id"]));
    expect(spans).toHaveLength(2);
  });

  it("retries 429/5xx honoring Retry-After, drops other 4xx, never throws", async () => {
    const f = fakeFetch([503, 200], { "retry-after": "0" });
    fd.init({ endpoint: "http://127.0.0.1:9", fetch: f.fn, release: null, flushOnExit: false, logLevel: "silent" });
    fd.trace("run", () => 1);
    await fd.flush();
    expect(f.calls).toHaveLength(2);

    const g = fakeFetch([400]);
    fd.init({ endpoint: "http://127.0.0.1:9", fetch: g.fn, release: null, flushOnExit: false, logLevel: "silent" });
    fd.trace("run", () => 1);
    await fd.flush();
    expect(g.calls).toHaveLength(1);

    const h = fakeFetch([new TypeError("fetch failed")]);
    fd.init({ endpoint: "http://127.0.0.1:9", fetch: h.fn, release: null, flushOnExit: false, logLevel: "silent", maxRetries: 0 });
    fd.trace("run", () => 1);
    await expect(fd.flush()).resolves.toBeUndefined();
  });

  it("sends the API key as a bearer token", async () => {
    const f = fakeFetch([200]);
    const key = ["fk", "test", "x".repeat(12)].join("_");
    fd.init({ endpoint: "http://127.0.0.1:9", apiKey: key, fetch: f.fn, release: null, flushOnExit: false, logLevel: "silent" });
    fd.trace("run", () => 1);
    await fd.flush();
    expect(f.calls[0]!.headers["authorization"]).toBe(`Bearer ${key}`);
  });
});

describe("memory exporter", () => {
  it("keeps traces kept out of export out of it", async () => {
    const mem = setup();
    fd.trace("eval", { export: false }, () => 1);
    expect(mem.traces).toHaveLength(0);
  });
});
