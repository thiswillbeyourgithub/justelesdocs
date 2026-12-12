/* Every element the guided tour (src/tour.js) points at exists on the search page.
 *
 * The tour finds its targets at run time (`find`: an id, else a selector), so a renamed
 * id in src/index.html does not fail to load: the step silently points at nothing.
 * This reads the STEPS table and the constants it names, and checks each anchor against
 * the page's ids. A selector is checked by its leading #id (the result rows under
 * #results only exist after a search, which scripts/check_ui.mjs walks in a browser).
 * Each step's caption key must exist in every language of src/i18n.js too.
 *
 * Written by Claude Code (Opus 5.5).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..", "src");
const tour = readFileSync(resolve(SRC, "tour.js"), "utf8");
const page = readFileSync(resolve(SRC, "index.html"), "utf8");
const strings = readFileSync(resolve(SRC, "i18n.js"), "utf8");

const constants = Object.fromEntries(
  [...tour.matchAll(/^const ([A-Z_]+) = "([^"]+)";/gm)].map((m) => [m[1], m[2]]));
const table = tour.match(/^const STEPS = \[\n([\s\S]*?)^\];/m)?.[1] ?? "";
const value = (raw) => (raw.startsWith('"') ? raw.slice(1, -1) : constants[raw]);
const steps = table.split("\n").filter((line) => line.includes("id:")).map((line) => ({
  line: line.trim(),
  anchors: [...line.matchAll(/\b(?:id|then):\s*("[^"]*"|[A-Z_]+)/g)].map((m) => value(m[1])),
  text: line.match(/\btext:\s*"([^"]+)"/)?.[1],
}));

test("the STEPS table was read", () => {
  assert.ok(steps.length >= 5, `found ${steps.length} steps`);
  for (const step of steps) assert.ok(step.anchors.every(Boolean), `an unresolved constant in: ${step.line}`);
});

test("every anchor names an id src/index.html carries", () => {
  const ids = new Set([...page.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  for (const step of steps) {
    for (const anchor of step.anchors) {
      const id = /^[\w-]+$/.test(anchor) ? anchor : anchor.match(/^#([\w-]+)/)?.[1];
      assert.ok(id, `"${anchor}" is neither an id nor a selector starting with one (${step.line})`);
      assert.ok(ids.has(id), `the tour points at #${id}, which src/index.html no longer has (${step.line})`);
    }
  }
});

test("every caption exists in each language", () => {
  const languages = [...strings.matchAll(/^  (\w\w): \{$/gm)].length;
  assert.ok(languages >= 2, "src/i18n.js has its per-language tables");
  for (const { text, line } of steps) {
    assert.ok(text, `a step without a caption: ${line}`);
    const count = [...strings.matchAll(new RegExp(`^\\s+${text}:`, "gm"))].length;
    assert.equal(count, languages, `${text} is in ${count} of ${languages} languages`);
  }
});
