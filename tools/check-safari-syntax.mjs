/**
 * Parse every module the site ships with this Mac's own JavaScriptCore, the engine of its Safari, so syntax that
 * Safari cannot parse (regex lookbehind before 16.4, class static blocks, ...) fails here instead of in a
 * visitor's browser, where one bad literal stops a whole module from loading. macOS only; skips elsewhere.
 *
 * From rfd4-proteina-webgpu, where one lookbehind in a library bundled by Mol* stopped its viewer on Safari 16.3.
 * Tests (`*.test.*`) are not shipped and are skipped.
 *
 *     npm run check:safari
 */
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";
if (!existsSync(JSC)) {
  console.log("check-safari-syntax: no system JavaScriptCore (macOS only); skipped");
  process.exit(0);
}
const files = [
  // What a site SHIPS, in whichever repository this is run from: colabfold-web's five code folders, or LocalFold's
  // page folder (which runs this out of its `web/` submodule; the submodule's own files are checked here).
  ...execFileSync("git", ["ls-files", "--", ...["shared", "cpu", "webgpu", "webgl", "fold", "app"]
    .filter((dir) => existsSync(dir)).flatMap((dir) => [`${dir}/*.js`, `${dir}/*.mjs`])], { encoding: "utf8" })
    .split("\n").filter((f) => f && !/\.test\./.test(f)),
];
const script = join(mkdtempSync(join(tmpdir(), "safari-syntax-")), "check.js");
writeFileSync(script, `let bad = 0;
for (const f of arguments) { try { checkModuleSyntax(read(f)); } catch (e) { bad++; print("FAIL " + f + ": " + e); } }
print("checked " + arguments.length + ", failed " + bad);`);
const r = spawnSync(JSC, [script, "--", ...files], { encoding: "utf8" });
process.stdout.write(r.stdout + r.stderr);
const safari = spawnSync("/usr/libexec/PlistBuddy", ["-c", "Print CFBundleShortVersionString", "/Applications/Safari.app/Contents/Info.plist"], { encoding: "utf8" }).stdout.trim();
if (safari) console.log(`(engine of this Mac's Safari ${safari})`);
process.exit(r.status !== 0 || /FAIL /.test(r.stdout) ? 1 : 0);
