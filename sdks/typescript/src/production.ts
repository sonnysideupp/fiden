/**
 * Production context: who a run was for, which conversation, which build, which feature flags, and
 * the tools each model call was given.
 *
 * Field names, environment variables, user-id hashing and the OpenTelemetry attributes are those of
 * fiden's Python `fiden.tracing.production`, so a trace from this SDK lands in the same
 * `trace.meta["production"]` fields as one from Python:
 *
 * | field         | OTel attribute written             | discovered from (first found)                       |
 * |---------------|------------------------------------|-----------------------------------------------------|
 * | `user`        | `user.id` (+ `fiden.user_id`)      | `setContext({ user })`, hashed by default           |
 * | `session`     | `session.id`, `gen_ai.conversation.id` | `setContext({ session })`                       |
 * | `environment` | `deployment.environment.name`      | FIDEN_ENVIRONMENT, DEPLOYMENT_ENVIRONMENT, VERCEL_ENV, ... |
 * | `service`     | `service.name` (resource)          | FIDEN_SERVICE, OTEL_SERVICE_NAME                    |
 * | `version`     | `service.version` (resource)       | FIDEN_VERSION, SERVICE_VERSION                      |
 * | `commit`      | `vcs.ref.head.revision`            | FIDEN_COMMIT_SHA, GITHUB_SHA, VERCEL_GIT_COMMIT_SHA, ..., .git |
 * | `branch`      | `vcs.ref.head.name`                | FIDEN_BRANCH, GITHUB_REF_NAME, ..., .git            |
 * | `dirty`       | `fiden.commit_dirty`               | given only                                          |
 * | `deploy`      | `deployment.id`                    | FIDEN_DEPLOY_ID, VERCEL_DEPLOYMENT_ID, ...          |
 * | `flags`       | `fiden.flags` (JSON object) and `feature_flag.evaluation` events | `setContext({ flags })` |
 */
import { createHmac } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { capture, isJsonObject, type Json } from "./values.js";

export interface BuildInfo {
  environment?: string;
  service?: string;
  version?: string;
  commit?: string;
  branch?: string;
  dirty?: boolean;
  deploy?: string;
}

/** Feature flags: a list of names (each `"true"`), or names with values (kept as text). */
export type Flags = readonly string[] | Readonly<Record<string, unknown>>;

// Environment variables that name the running build, by field, first found wins: fiden's own, then the
// CI and hosting platforms that set them, then Raindrop's (fiden.tracing.production.ENV).
export const BUILD_ENV: Record<Exclude<keyof BuildInfo, "dirty">, readonly string[]> = {
  commit: ["FIDEN_COMMIT_SHA", "GITHUB_SHA", "CI_COMMIT_SHA", "VERCEL_GIT_COMMIT_SHA", "RENDER_GIT_COMMIT",
    "HEROKU_SLUG_COMMIT", "SOURCE_VERSION", "RAILWAY_GIT_COMMIT_SHA", "CIRCLE_SHA1", "BUILDKITE_COMMIT",
    "RAINDROP_COMMIT_SHA"],
  branch: ["FIDEN_BRANCH", "GITHUB_REF_NAME", "CI_COMMIT_REF_NAME", "VERCEL_GIT_COMMIT_REF", "RENDER_GIT_BRANCH",
    "RAILWAY_GIT_BRANCH", "CIRCLE_BRANCH", "BUILDKITE_BRANCH", "RAINDROP_BRANCH"],
  deploy: ["FIDEN_DEPLOY_ID", "VERCEL_DEPLOYMENT_ID", "RENDER_DEPLOY_ID", "HEROKU_RELEASE_VERSION",
    "FLY_MACHINE_VERSION", "RAILWAY_DEPLOYMENT_ID"],
  environment: ["FIDEN_ENVIRONMENT", "DEPLOYMENT_ENVIRONMENT", "VERCEL_ENV", "RAILWAY_ENVIRONMENT_NAME"],
  service: ["FIDEN_SERVICE", "OTEL_SERVICE_NAME"],
  version: ["FIDEN_VERSION", "SERVICE_VERSION"],
};

/** The running build, from the environment (`BUILD_ENV`), else commit and branch from `.git` at `cwd`. */
export function discoverBuild(env: Record<string, string | undefined>, cwd?: string): BuildInfo {
  const found: BuildInfo = {};
  for (const [field, keys] of Object.entries(BUILD_ENV) as Array<[keyof typeof BUILD_ENV, readonly string[]]>) {
    const v = keys.map((k) => (env[k] ?? "").trim()).find((x) => x);
    if (v) found[field] = v;
  }
  if (found.commit === undefined && cwd !== undefined) {
    const [commit, branch] = gitHead(cwd);
    if (commit) {
      found.commit = commit;
      if (branch && found.branch === undefined) found.branch = branch;
    }
  }
  return found;
}

const isSha = (s: string): boolean => s.length >= 7 && s.length <= 64 && /^[0-9a-f]+$/i.test(s);

function isFile(p: string): boolean {
  try {
    return statSync(p).isFile();
  } catch {
    return false;
  }
}

function isDir(p: string): boolean {
  try {
    return statSync(p).isDirectory();
  } catch {
    return false;
  }
}

/** [commit, branch] of the checkout containing `start`, read from `.git` directly (no subprocess). */
export function gitHead(start: string): [string | undefined, string | undefined] {
  try {
    let d = resolve(start);
    for (;;) {
      let git = join(d, ".git");
      if (isFile(git)) {
        // a worktree or submodule: "gitdir: <path>"
        const text = readFileSync(git, "utf8").trim();
        if (!text.startsWith("gitdir:")) return [undefined, undefined];
        git = resolve(d, text.slice("gitdir:".length).trim());
      }
      if (isDir(git)) {
        const head = readFileSync(join(git, "HEAD"), "utf8").trim();
        if (!head.startsWith("ref:")) return [isSha(head) ? head : undefined, undefined];
        const ref = head.slice(4).trim();
        const branch = ref.replace(/^refs\/heads\//, "");
        let common = git;
        if (isFile(join(git, "commondir"))) common = resolve(git, readFileSync(join(git, "commondir"), "utf8").trim());
        for (const base of [git, common]) {
          if (isFile(join(base, ref))) {
            const sha = readFileSync(join(base, ref), "utf8").trim();
            return [isSha(sha) ? sha : undefined, branch];
          }
        }
        const packed = join(common, "packed-refs");
        if (isFile(packed)) {
          for (const line of readFileSync(packed, "utf8").split("\n")) {
            const parts = line.trim().split(/\s+/);
            if (parts.length === 2 && parts[1] === ref && isSha(parts[0] ?? "")) return [parts[0], branch];
          }
        }
        return [undefined, branch];
      }
      const up = dirname(d);
      if (up === d) return [undefined, undefined];
      d = up;
    }
  } catch {
    return [undefined, undefined];
  }
}

function flagText(v: unknown): string {
  if (typeof v === "boolean") return v ? "true" : "false";
  if (v === null || v === undefined) return "null";
  if (typeof v === "object") return stableJson(capture(v));
  return String(v);
}

/** JSON with object keys sorted, as Python's `json.dumps(..., sort_keys=True)` (flag values, `fiden.flags`). */
export function stableJson(value: Json): string {
  const sort = (v: Json): Json => {
    if (Array.isArray(v)) return v.map(sort);
    if (isJsonObject(v)) {
      const out: Record<string, Json> = {};
      for (const k of Object.keys(v).sort()) out[k] = sort(v[k] as Json);
      return out;
    }
    return v;
  };
  // Python's json.dumps separators: ", " and ": "
  return JSON.stringify(sort(value)).replace(/"(?:[^"\\]|\\.)*"|[,:]/g, (t) => (t === "," ? ", " : t === ":" ? ": " : t));
}

/** Feature flags as `{name: text}` (fiden.tracing.production.normalize_flags). */
export function normalizeFlags(value: Flags | undefined | null): Record<string, string> {
  if (value === undefined || value === null) return {};
  if (Array.isArray(value)) {
    const out: Record<string, string> = {};
    for (const k of value as readonly unknown[]) {
      if ((typeof k === "string" || typeof k === "number") && String(k).trim()) out[String(k)] = "true";
    }
    return out;
  }
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(value)) if (k.trim()) out[k] = flagText(v);
  return out;
}

// -- user ids -------------------------------------------------------------------------------------

export const USER_ID_MODES = ["hash", "keep", "drop"] as const;
export type UserIdMode = (typeof USER_ID_MODES)[number];
export const USER_ID_SALT_ENV = "FIDEN_USER_ID_SALT";
const DEFAULT_SALT = "fiden-user-id-v1";

/** `u_` and 16 hex characters of HMAC-SHA256(salt, id): the same id gives the same key, as in Python. */
export function hashUser(raw: string, salt?: string): string {
  return "u_" + createHmac("sha256", salt || DEFAULT_SALT).update(raw).digest("hex").slice(0, 16);
}

/** [the stored form of a raw user id, how it is stored] under `mode`. */
export function storeUser(raw: unknown, mode: UserIdMode, salt?: string): [string | undefined, "hashed" | "raw" | undefined] {
  if (raw === undefined || raw === null) return [undefined, undefined];
  const id = String(raw).trim();
  if (!id || mode === "drop") return [undefined, undefined];
  if (mode === "keep") return [id, "raw"];
  return [hashUser(id, salt), "hashed"];
}

// -- the tools a model call was given ---------------------------------------------------------------

export interface ToolDefinition {
  name: string;
  description?: string;
  input_schema?: Record<string, unknown>;
  type?: string;
}

/**
 * Tool declarations in any common shape as `[{name, description?, input_schema?, type?}]`: OpenAI
 * (`{type: "function", function: {...}}`, or the Responses API's flat form), Anthropic
 * (`input_schema`), MCP (`inputSchema`), the AI SDK (`inputSchema` / `parameters`), plain objects, or a
 * record of tools by name. `undefined` when `value` is not a list (unknown); `[]` stays `[]` (the model
 * was given none). As fiden.tracing.production.tool_definitions.
 */
export function toolDefinitions(value: unknown): ToolDefinition[] | undefined {
  let v: unknown = value;
  if (typeof v === "string") {
    try {
      v = JSON.parse(v) as unknown;
    } catch {
      return undefined;
    }
  }
  if (v !== null && typeof v === "object" && !Array.isArray(v)) {
    // a record of tools by name (the AI SDK's `tools`, Mastra's): the key is the name
    v = Object.entries(v as Record<string, unknown>).map(([name, t]) =>
      t !== null && typeof t === "object" ? { name, ...(t) } : { name },
    );
  }
  if (!Array.isArray(v)) return undefined;
  const out: ToolDefinition[] = [];
  for (let item of v as unknown[]) {
    if (typeof item === "string") {
      try {
        item = JSON.parse(item) as unknown;
      } catch {
        item = { name: item };
      }
    }
    if (item === null || typeof item !== "object") continue;
    const it = item as Record<string, unknown>;
    const fn = it["function"] !== null && typeof it["function"] === "object" ? (it["function"] as Record<string, unknown>) : it;
    const name = fn["name"] ?? it["name"] ?? it["id"];
    if (name === undefined || name === null || name === "") continue;
    const tool: ToolDefinition = { name: String(name) };
    if (fn["description"]) tool.description = String(fn["description"]);
    for (const k of ["input_schema", "inputSchema", "parameters", "json_schema"]) {
      const s = schemaOf(fn[k]);
      if (s) {
        tool.input_schema = s;
        break;
      }
    }
    const kind = it["type"];
    if (typeof kind === "string" && kind !== "function") tool.type = kind; // provider-defined tools
    out.push(tool);
  }
  return out;
}

/** A JSON Schema object, from a plain schema or a library's wrapper around one (the AI SDK's `jsonSchema`). */
function schemaOf(value: unknown): Record<string, unknown> | undefined {
  if (value === null || typeof value !== "object") return undefined;
  const wrapped = (value as { jsonSchema?: unknown }).jsonSchema;
  if (wrapped !== null && typeof wrapped === "object") return capture(wrapped) as Record<string, unknown>;
  const plain = capture(value);
  return isJsonObject(plain) ? plain : undefined;
}
