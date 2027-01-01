import { init, MemoryExporter, type FidenOptions } from "../src/index.js";

/** Tracing on, into memory only: no network, no files. */
export function setup(options: FidenOptions = {}): MemoryExporter {
  const memory = new MemoryExporter();
  init({ endpoint: false, release: null, flushOnExit: false, logLevel: "silent", exporters: [memory], ...options });
  return memory;
}

/** Lets promise callbacks (span closing on settle) run. */
export async function tick(n = 3): Promise<void> {
  for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r));
}

/** A string shaped like an API key, built at runtime so no key-shaped literal sits in the source. */
export function fakeKey(prefix = "sk"): string {
  return [prefix, "test", "a".repeat(8), "B".repeat(8), "1234"].join("-").replace(`${prefix}-test`, `${prefix}-proj`);
}
