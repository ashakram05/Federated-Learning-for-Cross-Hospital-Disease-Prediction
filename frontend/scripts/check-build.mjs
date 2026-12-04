// Inspect dist/ after a build: only app code and allowlisted aggregate JSON may ship.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { FIXED, PATTERNS } from "./stage-artifacts.mjs";

const DIST = resolve(dirname(fileURLToPath(import.meta.url)), "..", "dist");
const walk = (dir) => readdirSync(dir).flatMap((n) => (statSync(join(dir, n)).isDirectory() ? walk(join(dir, n)) : [join(dir, n)]));

const problems = [];
const files = walk(DIST).map((f) => relative(DIST, f).split(sep).join("/"));
for (const file of files) {
  if (/\.(csv|keras|h5|pt|pkl|npy|npz|pem|key|parquet)$/i.test(file)) problems.push(`forbidden file type: ${file}`);
  if (file.startsWith("artifacts/")) {
    const path = file.slice("artifacts/".length);
    if (path !== "manifest.json" && !FIXED.includes(path) && !PATTERNS.some((re) => re.test(path))) {
      problems.push(`artifact not on allowlist: ${file}`);
    }
  } else if (!/^(index\.html|assets\/[^/]+\.(js|css|svg|woff2?))$/.test(file)) {
    problems.push(`unexpected file: ${file}`);
  }
}
for (const file of files.filter((f) => f.endsWith(".js"))) {
  if (/BEGIN [A-Z ]*PRIVATE KEY/.test(readFileSync(join(DIST, file), "utf8"))) problems.push(`private key text in ${file}`);
}

if (problems.length) {
  console.error("Build content check FAILED:\n  " + problems.join("\n  "));
  process.exit(1);
}
console.log(`Build content check passed: ${files.length} files, ${files.filter((f) => f.startsWith("artifacts/")).length} allowlisted artifacts.`);
