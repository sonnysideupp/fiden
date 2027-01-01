import { describe, expect, it } from "vitest";
import * as fd from "../src/index.js";
import { toOtlpSpan } from "../src/otlp.js";
import { discoverBuild, normalizeFlags, toolDefinitions } from "../src/production.js";
import { setup } from "./helpers.js";

function attrs(span: ReturnType<typeof toOtlpSpan>): Record<string, unknown> {
  return Object.fromEntries(span.attributes.map((a) => [a.key, Object.values(a.value)[0]]));
}

describe("OTLP mapping", () => {
  it("writes GenAI conventions and fiden's own keys", async () => {
    const mem = setup();
    fd.trace("run", { session: "s", environment: "prod", flags: ["beta"] }, () => {
      fd.record("llm", "gpt", { inputs: { messages: [] }, output: "x", attrs: { model: "gpt-4o", provider: "openai", usage: { input_tokens: 3, output_tokens: 1 } } });
    });
    const t = mem.traces[0]!;
    const root = attrs(toOtlpSpan(t.root, t));
    expect(root).toMatchObject({ "fiden.kind": "component", "session.id": "s", "gen_ai.conversation.id": "s", "deployment.environment.name": "prod", "fiden.flags": '{"beta": "true"}' });
    const llm = attrs(toOtlpSpan(t.spans[1]!, t));
    expect(llm).toMatchObject({ "fiden.kind": "llm", "gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o", "gen_ai.provider.name": "openai", "gen_ai.usage.input_tokens": "3" });
  });
});

describe("production fields", () => {
  it("discovers the build from CI variables", () => {
    expect(discoverBuild({ GITHUB_SHA: "a".repeat(40), GITHUB_REF_NAME: "main", VERCEL_ENV: "preview" }, "/nonexistent")).toMatchObject({ commit: "a".repeat(40) });
  });
  it("normalizes flags and tool definitions from each provider's shape", () => {
    expect(normalizeFlags({ a: true, b: 2, c: "x" })).toEqual({ a: "true", b: "2", c: "x" });
    expect(toolDefinitions([{ type: "function", function: { name: "f", description: "d", parameters: { type: "object" } } }, { name: "g", input_schema: { type: "object" } }])?.map((t) => t.name)).toEqual(["f", "g"]);
  });
});
