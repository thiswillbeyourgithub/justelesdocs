/* src/compat.js, the "your browser is too old" banner, run in a vm context whose
 * built-ins are trimmed to look like an older browser.
 *
 * A managed Chromium 130 met the plain pdf.js build with "hashOriginal.toHex is not a
 * function" on every document and no hint of what to do about it.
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
  resolve(dirname(fileURLToPath(import.meta.url)), "..", "src", "compat.js"), "utf8");

/** Just enough DOM for compat.js: one body, elements with children and attributes. */
function fakeDocument(lang) {
  const element = (tag) => ({
    tag, children: [], attributes: {}, handlers: {}, parentNode: null, textContent: "",
    setAttribute(k, v) { this.attributes[k] = v; },
    addEventListener(type, fn) { this.handlers[type] = fn; },
    appendChild(c) { c.parentNode = this; this.children.push(c); },
    insertBefore(c) { c.parentNode = this; this.children.unshift(c); },
    removeChild(c) { this.children.splice(this.children.indexOf(c), 1); },
    get firstChild() { return this.children[0] || null; },
  });
  const body = element("body");
  return {
    readyState: "complete",
    documentElement: { lang },
    body,
    createElement: element,
    getElementById: (id) => body.children.find((c) => c.id === id) || null,
    addEventListener() {},
  };
}

/**
 * Run compat.js in a fresh context.
 *
 * @param {object} opts
 * @param {string[]} [opts.drop] - Built-ins to delete first, as "Ctor.prototype.name".
 * @param {boolean} [opts.current] - Add the built-ins only the newest browsers have
 *   (Node 22 has no Uint8Array.prototype.toHex either).
 * @param {string} [opts.lang] - The page's <html lang>.
 * @param {object} [opts.site] - window.__SITE__.
 */
function run({ drop = [], current = false, lang = "fr", site } = {}) {
  const document = fakeDocument(lang);
  const listeners = {};
  const ctx = vm.createContext({
    document, __SITE__: site,
    addEventListener: (type, fn) => { listeners[type] = fn; },
  });
  if (current) vm.runInContext("Uint8Array.prototype.toHex ||= function () {};", ctx);
  for (const path of drop) vm.runInContext(`delete ${path}`, ctx);
  vm.runInContext(SOURCE, ctx);
  const banner = () => document.getElementById("compat-banner");
  return { ctx, banner, listeners };
}

const CHROMIUM_130 = ["Uint8Array.prototype.toHex"];
const CHROMIUM_100 = ["Uint8Array.prototype.toHex", "Array.prototype.toSorted"];

test("a current browser gets no banner, not even for a 'not a function' error", () => {
  const { ctx, banner, listeners } = run({ current: true });
  assert.equal(banner(), null);
  ctx.__compat.note(new TypeError("hashOriginal.toHex is not a function"));
  listeners.error({ error: new TypeError("x is not a function") });
  assert.equal(banner(), null, "on a current browser that error is our bug, not theirs");
});

test("a browser under the legacy pdf.js floor is told so up front, in the page language", () => {
  const { banner } = run({ drop: CHROMIUM_100, lang: "fr" });
  assert.match(banner().textContent, /navigateur est trop ancien/);
  assert.equal(banner().attributes.role, "alert");
  assert.equal(run({ drop: CHROMIUM_100, lang: "en" }).banner().textContent.trim(),
               "Your browser is too old for this site: some pages will not work. Please update it, or try Firefox.");
});

test("Chromium 130 gets the banner when the viewer reports a missing API, not before", () => {
  const { ctx, banner } = run({ drop: CHROMIUM_130 });
  assert.equal(banner(), null, "130 is above the floor: nothing to say until something breaks");
  ctx.__compat.note(new Error("Network error"));
  assert.equal(banner(), null, "an error that is not about a missing API says nothing");
  ctx.__compat.note(new TypeError("hashOriginal.toHex is not a function"));
  assert.match(banner().textContent, /probablement parce que votre navigateur/);
});

test("an uncaught error and an unhandled rejection reach it too", () => {
  for (const [type, event] of [["error", { error: new TypeError("a.b is not a function") }],
                               ["unhandledrejection", { reason: new TypeError("Map is not a constructor") }]]) {
    const { banner, listeners } = run({ drop: CHROMIUM_130 });
    listeners[type](event);
    assert.ok(banner(), type);
  }
});

test("one banner, however many errors", () => {
  const { ctx, banner } = run({ drop: CHROMIUM_100 });
  ctx.__compat.note(new TypeError("x is not a function"));
  assert.equal(ctx.document.body.children.length, 1);
  assert.ok(banner());
});

test("the corpus overlay replaces the sentence, and the close button removes it", () => {
  const site = { strings: { en: { old_browser: "Update your browser to read the manuals." } } };
  const { banner } = run({ drop: CHROMIUM_100, lang: "en", site });
  assert.equal(banner().textContent.trim(), "Update your browser to read the manuals.");
  const close = banner().children[0];
  assert.equal(close.attributes["aria-label"], "Close");
  close.handlers.click();
  assert.equal(banner(), null);
});
