/* src/site.js's umami payloads: the page view and trackEvent's events carry the path
 * only, never the question that sits in location.search.
 *
 * Written by Claude Code (Opus 5.5).
 */
import { test } from "node:test";
import assert from "node:assert/strict";

// Just enough of a page for site.js and what it imports to load: "loading", so the bar,
// banner and footer wait for a DOMContentLoaded that never comes, and an <html> that
// theme.js can stamp. No __APP_CONFIG__, so no tracker tag is injected either.
globalThis.document = {
  readyState: "loading",
  documentElement: { lang: "fr", setAttribute() {}, removeAttribute() {}, dataset: {} },
  querySelectorAll: () => [],
  getElementById: () => null,
  addEventListener() {},
  dispatchEvent: () => true,
};
globalThis.window ??= globalThis;
globalThis.location ??= { pathname: "/", search: "", href: "https://docs.example.org/" };
const { trackEvent } = await import("../src/site.js");

/** What umami would send for each track() call, given its own default props. */
function recorder() {
  const sent = [];
  window.umami = {
    track: (fn) => sent.push(fn({ website: "id", url: location.pathname + location.search, title: "Docs" })),
  };
  return sent;
}

test("an event is named, carries its data, and the URL loses the question", () => {
  const sent = recorder();
  location.pathname = "/";
  location.search = "?q=une%20question%20intime";
  trackEvent("search", { results: 3 });
  assert.deepEqual(sent, [{ website: "id", url: "/", title: "Docs", name: "search", data: { results: 3 } }]);
  assert.doesNotMatch(JSON.stringify(sent), /question/);
});

test("an event without data sends no data key", () => {
  const sent = recorder();
  trackEvent("tour-start");
  assert.equal(sent[0].name, "tour-start");
  assert.equal("data" in sent[0], false);
});

test("no tracker (off, or blocked): nothing happens and nothing throws", () => {
  delete window.umami;
  assert.doesNotThrow(() => trackEvent("search", { results: 0 }));
  window.umami = { track: () => { throw new Error("tracker broke"); } };
  assert.doesNotThrow(() => trackEvent("search", { results: 0 }));
});
