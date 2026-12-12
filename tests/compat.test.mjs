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

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..", "src");
const SOURCE = readFileSync(resolve(SRC, "compat.js"), "utf8");
// src/error-banner.js, the red banners, borrows compat.js's strings and defers to it
// for the errors it explains, so the two are tested together, in page order.
const BANNERS = readFileSync(resolve(SRC, "error-banner.js"), "utf8");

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
 * @param {boolean} [opts.banners] - Also run error-banner.js after it, as pages do.
 */
function run({ drop = [], current = false, lang = "fr", site, banners = false } = {}) {
  const document = fakeDocument(lang);
  // type -> one function calling every listener added for it, in order.
  const listeners = {};
  const ctx = vm.createContext({
    document, __SITE__: site,
    addEventListener: (type, fn) => {
      const before = listeners[type];
      listeners[type] = before ? (e) => { before(e); fn(e); } : fn;
    },
  });
  if (current) vm.runInContext("Uint8Array.prototype.toHex ||= function () {};", ctx);
  for (const path of drop) vm.runInContext(`delete ${path}`, ctx);
  vm.runInContext(SOURCE, ctx);
  if (banners) vm.runInContext(BANNERS, ctx);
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

/* The red banners. */

const reds = (ctx) => {
  const stack = ctx.document.getElementById("banners");
  return stack ? stack.children : [];
};

test("an uncaught error on a current browser gets a red banner naming the file, in the page language", () => {
  const { ctx, listeners, banner } = run({ current: true, banners: true, lang: "en" });
  listeners.error({ message: "boom", filename: "https://docs.example.org/app.js", lineno: 12 });
  assert.equal(reds(ctx).length, 1);
  assert.equal(reds(ctx)[0].children[0].textContent, "Error: boom (app.js:12)");
  assert.equal(reds(ctx)[0].attributes.role, "alert");
  assert.equal(banner(), null, "no amber banner: a current browser is not to blame");
});

test("an unhandled rejection and a script that failed to load get theirs, in French", () => {
  const { ctx, listeners } = run({ current: true, banners: true, lang: "fr" });
  listeners.unhandledrejection({ reason: new Error("HTTP 500") });
  listeners.error({ target: { tagName: "SCRIPT", src: "/app.js", dataset: {} } });
  assert.deepEqual([...reds(ctx)].map((b) => b.children[0].textContent),
                   ["Erreur non gérée : HTTP 500", "Échec du chargement : /app.js"]);
});

test("the same error twice is one banner with a counter, and × frees it", () => {
  const { ctx, listeners } = run({ current: true, banners: true });
  listeners.error({ message: "boom" });
  listeners.error({ message: "boom" });
  assert.equal(reds(ctx).length, 1);
  assert.equal(reds(ctx)[0].children[1].textContent, " (×2)");
  reds(ctx)[0].children[2].handlers.click();
  assert.equal(reds(ctx).length, 0);
  listeners.error({ message: "boom" });
  assert.equal(reds(ctx).length, 1, "dismissed, so the next one shows again");
});

test("left alone: an image, the optional umami tag, an opaque cross-origin error", () => {
  const { ctx, listeners } = run({ current: true, banners: true });
  listeners.error({ target: { tagName: "IMG", src: "/x.png", dataset: {} } });
  listeners.error({ target: { tagName: "SCRIPT", src: "https://u.example.org/script.js", dataset: { optional: "1" } } });
  listeners.error({ message: "Script error." });
  assert.equal(reds(ctx).length, 0);
});

test("a missing API on an old browser gets the amber sentence, not a red banner", () => {
  const { ctx, listeners, banner } = run({ drop: CHROMIUM_130, banners: true });
  listeners.error({ error: new TypeError("hashOriginal.toHex is not a function"), message: "x" });
  assert.ok(banner());
  assert.equal(reds(ctx).length, 0);
  listeners.error({ error: new Error("Network error"), message: "Network error" });
  assert.equal(reds(ctx).length, 1, "anything else is still shown in red");
});

test("no more than six distinct banners", () => {
  const { ctx, listeners } = run({ current: true, banners: true });
  for (let i = 0; i < 10; i++) listeners.error({ message: `e${i}` });
  assert.equal(reds(ctx).length, 6);
});
