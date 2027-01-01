// The built package, as a user's project loads it: every entry point imports (ESM) and requires
// (CommonJS) from the package name, each with its type declarations, and nothing beyond Node itself
// is needed at runtime.
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
const require = createRequire(join(root, "package.json"));
const failures = [];

if (Object.keys(pkg.dependencies ?? {}).length) failures.push(`runtime dependencies: ${Object.keys(pkg.dependencies)}`);

const EXPECT = {
  ".": ["init", "trace", "tool", "llm", "agent", "retriever", "component", "flush", "streamText", "enableLive", "feedback"],
  "./ai-sdk": ["fidenTelemetry"],
  "./openai": ["wrapOpenAI"],
  "./anthropic": ["wrapAnthropic"],
  "./openai-agents": ["FidenTracingProcessor"],
  "./otel": ["FidenSpanProcessor"],
  "./server": ["serve", "fidenHandler", "fidenNodeHandler", "handleRun"],
};

for (const [entry, spec] of Object.entries(pkg.exports)) {
  if (entry === "./package.json") continue;
  const name = entry === "." ? pkg.name : `${pkg.name}/${entry.slice(2)}`;
  for (const [how, target] of [["import", spec.import], ["require", spec.require]]) {
    if (!existsSync(join(root, target.types))) failures.push(`${name} (${how}): no ${target.types}`);
    let mod;
    try {
      mod = how === "import" ? await import(name) : require(name);
    } catch (error) {
      failures.push(`${name} (${how}): ${error.message}`);
      continue;
    }
    for (const k of EXPECT[entry] ?? []) if (!(k in mod)) failures.push(`${name} (${how}): no export ${k}`);
  }
}

// one process-wide state, even with both builds loaded
const esm = await import(pkg.name);
const cjs = require(pkg.name);
esm.init({ endpoint: false, release: null, flushOnExit: false, logLevel: "silent" });
const inner = cjs.tool(() => cjs.currentTrace()?.name, { name: "inner" });
const seen = esm.trace("shared", () => inner());
if (seen !== "shared") failures.push(`ESM and CommonJS builds do not share the active trace (got ${seen})`);

if (failures.length) {
  console.error(failures.map((f) => `  x ${f}`).join("\n"));
  process.exit(1);
}
console.log(`package ok: ${Object.keys(pkg.exports).length - 1} entry points, ESM and CommonJS, with types`);
