/* The "your browser is too old" banner.

   A CLASSIC script, loaded first in every page and written without any syntax newer
   than ES2017 (no `?.`, no `??`, no class fields): a browser too old for the modules
   cannot parse them, so nothing in a module would ever run to tell the reader why the
   page is blank. For the same reason its two sentences live here and not in i18n.js,
   which is a module. A corpus can still replace them through its string overlay, under
   the keys `old_browser` and `old_browser_error`.

   Two triggers:

   1. Up front, when the browser lacks Array.prototype.toSorted (Chrome 110, Firefox
      115, Safari 16). That is the floor of pdf.js's LEGACY build, which
      scripts/vendor.py ships, and src/ itself needs less. Checked here, before
      pdf.mjs loads, because the legacy build polyfills globals as it loads.
   2. At runtime, when an error reads like a missing API ("x.toHex is not a function",
      which is how a managed Chromium 130 met the plain pdf.js build). Only armed when
      Uint8Array.prototype.toHex is missing natively, i.e. on browsers older than
      Chrome 140, Firefox 133 and Safari 18.2: on a current browser the same message is
      a bug of ours, and blaming the reader's browser for it would be a lie.
      Uncaught errors are seen through `error` and `unhandledrejection`; the viewer
      catches its own and hands them to `__compat.note(error)`.

   Written by Claude Code (Opus 5.5). */
(function (g) {
  "use strict";

  var STRINGS = {
    fr: {
      old_browser: "Votre navigateur est trop ancien pour ce site : certaines pages ne fonctionneront pas. Mettez-le à jour, ou essayez Firefox.",
      old_browser_error: "Une erreur est survenue, probablement parce que votre navigateur est trop ancien. Mettez-le à jour, ou essayez Firefox.",
      old_browser_close: "Fermer",
      // The red banners of src/error-banner.js, which borrows say() from here so both
      // classic scripts pick the language the same way.
      error_load: "Échec du chargement : {0}",
      error_uncaught: "Erreur : {0}",
      error_unhandled: "Erreur non gérée : {0}",
      error_close: "Fermer ce message d'erreur",
    },
    en: {
      old_browser: "Your browser is too old for this site: some pages will not work. Please update it, or try Firefox.",
      old_browser_error: "Something went wrong, most likely because your browser is too old. Please update it, or try Firefox.",
      old_browser_close: "Close",
      error_load: "Failed to load: {0}",
      error_uncaught: "Error: {0}",
      error_unhandled: "Unhandled error: {0}",
      error_close: "Close this error message",
    },
  };
  var BANNER_ID = "compat-banner";
  var COMPAT_ERROR = /is not a function|is not a constructor|is not defined|is not iterable/;

  var outdated = typeof Array.prototype.toSorted !== "function";
  var atRisk = typeof Uint8Array.prototype.toHex !== "function";

  /* The page language at the time the banner shows: i18n.js has set <html lang> from the
     reader's choice by then, or the page still carries the corpus default stage.py wrote. */
  function say(key) {
    var doc = g.document;
    var lang = String((doc && doc.documentElement && doc.documentElement.lang) || "").slice(0, 2);
    var overlay = (g.__SITE__ && g.__SITE__.strings) || {};
    var own = overlay[lang] && overlay[lang][key];
    if (own) return own;
    return (STRINGS[lang] || STRINGS.en)[key];
  }

  function show(key, reason) {
    var doc = g.document;
    if (!doc || doc.getElementById(BANNER_ID)) return;
    var bar = doc.createElement("div");
    bar.id = BANNER_ID;
    bar.className = "compat-banner";
    bar.setAttribute("role", "alert");
    bar.title = reason;
    bar.textContent = say(key) + " ";
    var close = doc.createElement("button");
    close.type = "button";
    close.textContent = "×";
    close.setAttribute("aria-label", say("old_browser_close"));
    close.addEventListener("click", function () { bar.parentNode.removeChild(bar); });
    bar.appendChild(close);
    doc.body.insertBefore(bar, doc.body.firstChild);
  }

  function whenReady(fn) {
    var doc = g.document;
    if (!doc) return;
    if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", fn);
    else fn();
  }

  function describe(x) {
    if (x && typeof x === "object" && "message" in x) return String(x.name) + ": " + String(x.message);
    return String(x);
  }

  /* Whether this banner explains `error`: src/error-banner.js asks, so a missing API on
     an old browser gets the sentence that says what to do rather than a raw red one. */
  function blames(error) {
    return atRisk && COMPAT_ERROR.test(describe(error));
  }

  function note(error) {
    if (blames(error)) whenReady(function () { show("old_browser_error", describe(error)); });
  }

  g.__compat = { outdated: outdated, atRisk: atRisk, note: note, blames: blames, say: say };

  if (outdated) whenReady(function () { show("old_browser", "no Array.prototype.toSorted"); });
  if (g.addEventListener) {
    g.addEventListener("error", function (e) { note(e.error || e.message); });
    g.addEventListener("unhandledrejection", function (e) { note(e.reason); });
  }
})(globalThis);
