/**
 * The real Python fiden, from this checkout, for the end-to-end tests: `uv run --frozen fiden ...`
 * started from the repository root, on free ports, into temporary files.
 */
import { type ChildProcess, execFile, spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** The fiden checkout to run (default: this one; FIDEN_E2E_REPO runs another, read-only). */
export const REPO = process.env["FIDEN_E2E_REPO"] || resolve(dirname(fileURLToPath(import.meta.url)), "../../..");

export function tempDir(): string {
  return mkdtempSync(join(tmpdir(), "fiden-ts-e2e-"));
}

export function freePort(): Promise<number> {
  return new Promise((ok, fail) => {
    const s = createServer();
    s.once("error", fail);
    s.listen(0, "127.0.0.1", () => {
      const port = (s.address() as { port: number }).port;
      s.close(() => ok(port));
    });
  });
}

export interface Proc {
  url: string;
  output: () => string;
  stop: () => Promise<void>;
}

/** Start `fiden <args>` and wait until `ready` (a URL path) answers. */
export async function fiden(args: string[], port: number, ready = "/health"): Promise<Proc> {
  let out = "";
  const child: ChildProcess = spawn("uv", ["run", "--frozen", "fiden", ...args], {
    cwd: REPO,
    env: { ...process.env, NO_COLOR: "1", FIDEN_LIVE: "" },
    stdio: ["ignore", "pipe", "pipe"],
  });
  child.stdout?.on("data", (d: Buffer) => (out += d.toString()));
  child.stderr?.on("data", (d: Buffer) => (out += d.toString()));
  const url = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 90_000;
  for (;;) {
    if (child.exitCode !== null) throw new Error(`fiden ${args[0]} exited: ${out}`);
    try {
      const r = await fetch(url + ready, ready === "/v1/traces" ? { method: "POST", headers: { "content-type": "application/json" }, body: "{}" } : {});
      if (r.status < 500) break;
    } catch {
      // not up yet
    }
    if (Date.now() > deadline) throw new Error(`fiden ${args[0]} did not start: ${out}`);
    await new Promise((r) => setTimeout(r, 200));
  }
  return {
    url,
    output: () => out,
    stop: () =>
      new Promise<void>((ok) => {
        if (child.exitCode !== null) return ok();
        child.once("exit", () => ok());
        child.kill("SIGINT");
        setTimeout(() => child.kill("SIGKILL"), 5000).unref();
      }),
  };
}

/** Run a Python snippet with this checkout's fiden; its stdout parsed as JSON. */
export function python(code: string, env: Record<string, string> = {}): Promise<unknown> {
  return new Promise((ok, fail) => {
    execFile("uv", ["run", "--frozen", "python", "-c", code], { cwd: REPO, env: { ...process.env, ...env }, maxBuffer: 64 << 20 }, (err, stdout, stderr) => {
      if (err) return fail(new Error(`${err.message}\n${stderr}`));
      try {
        ok(JSON.parse(stdout));
      } catch {
        fail(new Error(`not JSON: ${stdout}\n${stderr}`));
      }
    });
  });
}

export async function until<T>(what: string, fn: () => Promise<T | undefined>, timeoutMs = 20_000): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const v = await fn().catch(() => undefined);
    if (v !== undefined) return v;
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 100));
  }
}

/** Summarize a traces file with Python's own `Trace.from_dict`: what fiden reads back. */
export const READ_TRACES = `
import json, sys
from fiden.tracing.span import Trace
out = []
for line in open(sys.argv[1] if len(sys.argv) > 1 else __import__("os").environ["TRACES"]):
    t = Trace.from_dict(json.loads(line))
    out.append({
        "trace_id": t.trace_id, "name": t.name, "error": t.error, "case_id": t.case_id,
        "meta": t.meta, "outcome": t.outcome,
        "spans": [{"name": s.name, "kind": s.kind, "parent": s.parent_id, "id": s.span_id, "model": s.model,
                   "usage": s.usage, "error": s.error, "error_type": s.error_type, "finish_reason": s.finish_reason,
                   "tools": s.attrs.get("tools"), "component": s.component} for s in t.spans],
    })
print(json.dumps(out, default=str))
`;
