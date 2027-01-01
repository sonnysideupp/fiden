// Builds dist/esm (ES modules) and dist/cjs (CommonJS), each with its own type declarations.
//
// Both builds use TypeScript's NodeNext mode, which decides a file's module format from the nearest
// package.json. The CommonJS build therefore compiles a copy of src/ that sits under a package.json
// saying "commonjs", so no deprecated resolution mode is needed.
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const tsc = join(root, "node_modules", "typescript", "bin", "tsc");
const staging = join(root, ".build-cjs");

function run(project) {
  execFileSync(process.execPath, [tsc, "-p", project], { cwd: root, stdio: "inherit" });
}

function write(path, value) {
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n");
}

rmSync(join(root, "dist"), { recursive: true, force: true });
rmSync(staging, { recursive: true, force: true });
try {
  run("tsconfig.build.json");
  write(join(root, "dist", "esm", "package.json"), { type: "module" });

  mkdirSync(staging, { recursive: true });
  cpSync(join(root, "src"), join(staging, "src"), { recursive: true });
  write(join(staging, "package.json"), { type: "commonjs" });
  write(join(staging, "tsconfig.json"), {
    extends: "../tsconfig.build.json",
    compilerOptions: { rootDir: "src", outDir: "../dist/cjs", declarationMap: false, sourceMap: false },
    include: ["src"],
  });
  run(join(".build-cjs", "tsconfig.json"));
  write(join(root, "dist", "cjs", "package.json"), { type: "commonjs" });
} finally {
  rmSync(staging, { recursive: true, force: true });
}
