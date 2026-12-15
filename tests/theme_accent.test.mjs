/* The dark theme keeps the light accent (src/app.css).
 *
 * House rule since 2026-12-14: one #8a5cf0 violet in both themes, the old paler
 * #b48bff read as pink at night. So :root is the single source of --accent and
 * --accent-rgb, and neither dark trigger may redefine them. Static: reads the CSS.
 *
 * Written by Claude Code (Opus 5.5).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const css = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), "..", "src", "app.css"), "utf8");
const block = (selector) => {
  const at = css.indexOf(selector + " {");
  assert.ok(at >= 0, `rule ${selector} not found`);
  return css.slice(at, css.indexOf("}", at));
};

test(":root carries the house violet", () => {
  const root = block(":root");
  assert.match(root, /--accent:\s*#8a5cf0;/);
  assert.match(root, /--accent-rgb:\s*138 92 240;/);
});

test("neither dark trigger redefines the accent", () => {
  for (const sel of [':root:not([data-theme="light"])', ':root[data-theme="dark"]']) {
    assert.doesNotMatch(block(sel), /--accent(-rgb)?\s*:/, `${sel} redefines the accent`);
  }
  assert.ok(!css.includes("--d-accent") && !/b48bff/i.test(css), "the pale dark accent is back");
});
