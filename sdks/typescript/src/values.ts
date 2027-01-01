/**
 * Values that cross a component boundary, captured as plain JSON.
 *
 * A span keeps a copy of its inputs taken when it starts (an agent's message list is mutated as the
 * run goes on) and of its output when it ends. Capture never throws and never calls user code other
 * than a value's own `toJSON`: circular references, functions, symbols, bigints, typed arrays and
 * errors each become readable JSON. Long strings are cut the way fiden's Python codec cuts them
 * (`fiden.tracing.codec.MAX_STR`), so a trace reads the same whichever SDK wrote it.
 */

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

/** fiden's Python codec keeps strings up to this many characters (`fiden.tracing.codec.MAX_STR`). */
export const MAX_STRING = 20_000;
const MAX_DEPTH = 40; // as the Python codec
const MAX_ITEMS = 10_000; // array items and object keys kept per level

export interface CaptureOptions {
  /** Longest string kept; longer ones are cut with a note of how much was cut. */
  maxString?: number;
}

export function cut(text: string, maxString: number = MAX_STRING): string {
  return text.length <= maxString ? text : `${text.slice(0, maxString)}... [${text.length - maxString} chars cut]`;
}

/** `value` as plain JSON (see the module comment). */
export function capture(value: unknown, options: CaptureOptions = {}): Json {
  const maxString = options.maxString ?? MAX_STRING;
  const seen = new WeakSet<object>();

  const walk = (v: unknown, depth: number): Json => {
    if (v === null || v === undefined) return null;
    switch (typeof v) {
      case "string":
        return cut(v, maxString);
      case "boolean":
        return v;
      case "number":
        return Number.isFinite(v) ? v : String(v); // NaN, Infinity: JSON has no such number
      case "bigint":
        return v.toString();
      case "symbol":
        return v.toString();
      case "function":
        return `<function ${v.name || "anonymous"}>`;
      default:
        break;
    }
    const obj = v;
    if (depth > MAX_DEPTH) return "<max depth>";
    if (seen.has(obj)) return "<circular>";
    if (obj instanceof Date) return Number.isNaN(obj.getTime()) ? "Invalid Date" : obj.toISOString();
    if (obj instanceof RegExp) return obj.toString();
    if (obj instanceof URL) return obj.href;
    if (ArrayBuffer.isView(obj) || obj instanceof ArrayBuffer) {
      return `<${(obj).byteLength} bytes>`;
    }
    seen.add(obj);
    try {
      if (obj instanceof Error) {
        const out: Record<string, Json> = { name: obj.name, message: cut(obj.message, maxString) };
        const code = (obj as { code?: unknown }).code;
        if (typeof code === "string" || typeof code === "number") out["code"] = code;
        const status = (obj as { status?: unknown }).status;
        if (typeof status === "number") out["status"] = status;
        return out;
      }
      if (Array.isArray(obj)) {
        const items = obj.slice(0, MAX_ITEMS).map((x) => walk(x, depth + 1));
        if (obj.length > MAX_ITEMS) items.push(`<${obj.length - MAX_ITEMS} more items>`);
        return items;
      }
      if (obj instanceof Map) {
        const out: Record<string, Json> = {};
        let n = 0;
        for (const [k, x] of obj) {
          if (n++ >= MAX_ITEMS) break;
          out[typeof k === "string" ? k : JSON.stringify(walk(k, depth + 1))] = walk(x, depth + 1);
        }
        return out;
      }
      if (obj instanceof Set) return [...obj].slice(0, MAX_ITEMS).map((x) => walk(x, depth + 1));
      if (typeof (obj as { then?: unknown }).then === "function") return "<promise>";
      const toJSON = (obj as { toJSON?: unknown }).toJSON;
      if (typeof toJSON === "function") {
        try {
          const j = (toJSON as () => unknown).call(obj);
          if (j !== obj) return walk(j, depth + 1);
        } catch {
          return `<${obj.constructor?.name ?? "object"}>`;
        }
      }
      const out: Record<string, Json> = {};
      let n = 0;
      for (const k of Object.keys(obj)) {
        if (n++ >= MAX_ITEMS) break;
        let x: unknown;
        try {
          x = (obj as Record<string, unknown>)[k];
        } catch {
          x = "<unreadable>"; // a getter that throws
        }
        if (x === undefined || typeof x === "function") continue; // as JSON.stringify drops them
        out[k] = walk(x, depth + 1);
      }
      return out;
    } finally {
      seen.delete(obj); // the same object twice in one value (not a cycle) is kept both times
    }
  };

  try {
    return walk(value, 0);
  } catch {
    return "<unreadable>";
  }
}

/**
 * Plain JSON in the tagged form fiden's Python codec stores (`fiden.tracing.codec.encode`): every
 * object becomes `{"__dict__": {...}}`, so a key such as `__tuple__` in user data is never misread.
 */
export function encode(value: Json): unknown {
  if (Array.isArray(value)) return value.map(encode);
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) out[k] = encode(v);
    return { __dict__: out };
  }
  return value;
}

/** Applies `fn` to every string leaf of `value` (object keys are left alone). */
export function mapStrings(value: Json, fn: (s: string) => string): Json {
  if (typeof value === "string") return fn(value);
  if (Array.isArray(value)) return value.map((v) => mapStrings(v, fn));
  if (value !== null && typeof value === "object") {
    const out: Record<string, Json> = {};
    for (const [k, v] of Object.entries(value)) out[k] = mapStrings(v, fn);
    return out;
  }
  return value;
}

/** A JSON array or object given as text, parsed; any other value as it is (as Python's `maybe_json`). */
export function maybeJson(value: unknown): unknown {
  if (typeof value !== "string" || !(value.startsWith("[") || value.startsWith("{"))) return value;
  try {
    return JSON.parse(value) as unknown;
  } catch {
    return value;
  }
}

export function isJsonObject(value: Json | undefined): value is { [key: string]: Json } {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
