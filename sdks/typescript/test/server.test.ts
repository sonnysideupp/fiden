import { afterEach, describe, expect, it } from "vitest";
import * as fd from "../src/index.js";
import { fidenHandler, serve } from "../src/server.js";
import { setup } from "./helpers.js";

afterEach(async () => {
  delete process.env["FIDEN_TEST_SECRET"];
  await fd.shutdown();
});

const lookup = fd.tool(async function lookup(id: string) {
  if (id === "bad") throw new Error("no such order");
  return { id, status: "shipped" };
});

async function agent(input: Record<string, unknown>, config: Record<string, unknown>) {
  const order = await lookup(String(input["order"]));
  return `${String(config["greeting"] ?? "hi")}: ${order.status}`;
}

describe("the HTTP run contract", () => {
  it("runs the agent with the case's input and config, returning output, steps and trace", async () => {
    const mem = setup();
    const secret = ["t", "s", Math.random().toString(36).slice(2)].join("");
    process.env["FIDEN_TEST_SECRET"] = secret;
    const handler = fidenHandler(agent);
    const post = (headers: Record<string, string>, body: unknown) =>
      handler(new Request("http://x/agent", { method: "POST", headers: { "content-type": "application/json", ...headers }, body: JSON.stringify(body) }));
    const ok = await post({ "x-fiden-test": secret }, { input: { order: "42" }, config: { greeting: "hello" } });
    expect(ok.status).toBe(200);
    const doc = (await ok.json()) as Record<string, unknown>;
    expect(doc["output"]).toBe("hello: shipped");
    expect(doc["steps"]).toEqual([{ tool: "lookup", input: { id: "42" }, output: { id: "42", status: "shipped" }, error: null }]);
    expect((doc["trace"] as Record<string, unknown>)["name"]).toBe("run");
    expect(mem.traces).toHaveLength(0); // fiden's own runs are not production traces

    expect((await post({ "x-fiden-test": "wrong" }, { input: {} })).status).toBe(403);
    expect((await post({}, { input: {} })).status).toBe(403);
    const failed = await post({ "x-fiden-test": secret }, { input: { order: "bad" } });
    expect(failed.status).toBe(500);
    const f = (await failed.json()) as Record<string, unknown>;
    expect(f["error"]).toContain("no such order");
    expect((f["steps"] as Array<Record<string, unknown>>)[0]!["error"]).toContain("no such order");
  });

  it("refuses a mounted handler without a secret, serves loopback without one", async () => {
    setup();
    const res = await fidenHandler(agent)(new Request("http://x/agent", { method: "POST", headers: { "content-type": "application/json" }, body: "{}" }));
    expect(res.status).toBe(403);
    const { url, close } = await serve(agent, { port: 0 });
    try {
      const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ input: { order: "1" } }) });
      expect(r.status).toBe(200);
      expect(((await r.json()) as Record<string, unknown>)["output"]).toBe("hi: shipped");
      expect((await fetch(url.replace("/agent", "/other"))).status).toBe(404);
    } finally {
      await close();
    }
  });

  it("answers fd.http_agent at its origin: GET /health and POST /replay", async () => {
    setup();
    const { url, origin, close } = await serve(agent, { port: 0, name: "support-agent" });
    try {
      expect(url).toBe(`${origin}/agent`);
      const health = await fetch(`${origin}/health`);
      expect(health.status).toBe(200);
      expect(await health.json()).toMatchObject({ ok: true, eventName: "support-agent" });
      // fd.http_agent's body: the Workshop fields, and fiden's input and config
      const body = { replayRunId: "fdn-1", messages: [{ role: "user", content: "1" }], userMessage: "1", input: { order: "1" }, config: { greeting: "hey" } };
      const r = await fetch(`${origin}/replay`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      expect(r.status).toBe(200);
      const doc = (await r.json()) as Record<string, unknown>;
      expect(doc["output"]).toBe("hey: shipped");
      expect(doc["steps"]).toEqual([{ tool: "lookup", input: { id: "1" }, output: { id: "1", status: "shipped" }, error: null }]);
    } finally {
      await close();
    }
  });
});
