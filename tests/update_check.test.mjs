/* src/update-check.js, the stale-tab reload, run in a vm context with a fake fetch,
 * sessionStorage and location.
 *
 * Written by Claude Code (Opus 5.5).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const SOURCE = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), "..", "src", "update-check.js"), "utf8");

/**
 * Load update-check.js as a page running `local` whose server answers `remote`.
 *
 * @returns {{ctx: object, reloads: () => number, store: Map, settle: () => Promise<void>}}
 */
function page({ local = "0.1.0", remote = "0.2.0", touring = false, offline = false, stored } = {}) {
  let reloads = 0;
  const store = new Map(stored ? [["justelesdocs.update_tried", JSON.stringify(stored)]] : []);
  let pending = Promise.resolve();
  const ctx = vm.createContext({
    __APP_VERSION__: local,
    Date, JSON, Promise,
    fetch: (url, init) => {
      assert.equal(url, "app-version.js");
      assert.equal(init.cache, "no-store");
      return offline ? Promise.reject(new TypeError("offline"))
        : Promise.resolve({ ok: true, text: () => Promise.resolve(`window.__APP_VERSION__ = "${remote}";\n`) });
    },
    sessionStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    location: { reload: () => { reloads += 1; } },
    document: { body: { classList: { contains: (c) => touring && c === "touring" } },
                addEventListener() {}, visibilityState: "visible" },
    addEventListener() {},
  });
  vm.runInContext(SOURCE, ctx);
  const settle = () => new Promise((r) => setTimeout(r, 0));
  return { ctx, reloads: () => reloads, store, settle };
}

test("a tab on an older build reloads once and remembers it tried", async () => {
  const { reloads, store, settle } = page();
  await settle();
  assert.equal(reloads(), 1);
  assert.equal(JSON.parse(store.get("justelesdocs.update_tried")).version, "0.2.0");
});

test("the same version is not reloaded for", async () => {
  const { reloads, settle } = page({ remote: "0.1.0" });
  await settle();
  assert.equal(reloads(), 0);
});

test("a version this tab already tried is not retried at once, so a bad deploy never loops", async () => {
  const { reloads, settle } = page({ stored: { version: "0.2.0", at: Date.now() } });
  await settle();
  assert.equal(reloads(), 0);
});

test("never during the tour, never offline", async () => {
  for (const opts of [{ touring: true }, { offline: true }]) {
    const { reloads, settle } = page(opts);
    await settle();
    assert.equal(reloads(), 0, JSON.stringify(opts));
  }
});

test("shouldReload: retry after ten minutes, or at once when the connection comes back", () => {
  const { ctx } = page({ remote: "0.1.0" });
  const { shouldReload } = ctx.__updateCheck;
  const now = 1_000_000_000;
  const tried = { version: "0.2.0", at: now - 60_000 };
  assert.equal(shouldReload("0.1.0", "0.2.0", tried, now, false), false);
  assert.equal(shouldReload("0.1.0", "0.2.0", tried, now, true), true);
  assert.equal(shouldReload("0.1.0", "0.2.0", { ...tried, at: now - 11 * 60_000 }, now, false), true);
  assert.equal(shouldReload("0.1.0", "0.3.0", tried, now, false), true, "a newer version than the one tried");
  assert.equal(shouldReload(undefined, "0.2.0", null, now, false), false, "an unstaged tree has no version");
});

test("extractAppVersion reads what stage.py writes", () => {
  const { ctx } = page({ remote: "0.1.0" });
  assert.equal(ctx.__updateCheck.extractAppVersion('/* Generated */\nwindow.__APP_VERSION__ = "1.2.3";\n'), "1.2.3");
  assert.equal(ctx.__updateCheck.extractAppVersion("<!doctype html>"), null);
});
