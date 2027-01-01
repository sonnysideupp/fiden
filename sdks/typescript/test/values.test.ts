import { describe, expect, it } from "vitest";
import { capture, cut, encode, maybeJson } from "../src/values.js";
import { RedactionRules, Redactor } from "../src/redact.js";
import { fakeKey } from "./helpers.js";

describe("capture", () => {
  it("makes anything JSON without throwing", () => {
    const a: Record<string, unknown> = { n: 1 };
    a["self"] = a;
    const v = capture({ a, f: function named() {}, big: 10n, nan: NaN, d: new Date(0), m: new Map([["k", 1]]), e: new TypeError("x") });
    expect(v).toMatchObject({
      a: { n: 1, self: "<circular>" },
      big: "10",
      nan: "NaN",
      d: "1970-01-01T00:00:00.000Z",
      e: { name: "TypeError", message: "x" },
    });
  });
  it("cuts long strings as Python does", () => {
    expect(cut("abcdef", 3)).toBe("abc... [3 chars cut]");
  });
  it("encodes objects in Python's tagged form", () => {
    expect(encode({ a: [1, { b: 2 }] })).toEqual({ __dict__: { a: [1, { __dict__: { b: 2 } }] } });
  });
  it("parses only JSON objects and arrays, like Python's maybe_json", () => {
    expect(maybeJson('{"a":1}')).toEqual({ a: 1 });
    expect(maybeJson("42")).toBe("42");
  });
});

describe("redaction", () => {
  it("replaces secrets by default, other PII when asked", () => {
    const key = fakeKey();
    const r = new Redactor(new RedactionRules(["secret", "email"]));
    const text = r.redact(`key ${key} mail a.b@example.com and again a.b@example.com`);
    expect(text).not.toContain(key);
    expect(text).toContain("<email_1>");
    expect(text.match(/<email_1>/g)).toHaveLength(2);
    expect(r.redact("nothing here")).toBe("nothing here");
  });
});
