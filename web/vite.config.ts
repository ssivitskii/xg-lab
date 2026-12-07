import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { defineConfig } from "vitest/config";

// версия данных: хэш JSON из public/data, чтобы браузер не держал старые веса из кэша
function dataVersion(): string {
  const hash = createHash("sha256");
  const files = ["model.json", "matches.json", "keepers.json", "skill.json", ...readdirSync("public/data/shots").map(f => `shots/${f}`)];
  for (const f of files.sort()) hash.update(readFileSync(`public/data/${f}`));
  return hash.digest("hex").slice(0, 10);
}

export default defineConfig({
  base: "./",
  define: { __DATA_VERSION__: JSON.stringify(dataVersion()) },
  test: { environment: "node" },
});
