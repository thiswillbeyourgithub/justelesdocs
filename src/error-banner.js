/* Red, dismissible error banners stacked at the top of the page.

   A failure is shown to the reader as an explicit red banner (the real message and the
   file it came from), never only in the console nobody opens. Several errors stack as
   separate banners; an identical one bumps a "(×N)" counter instead of piling up, and
   a cap keeps a storm of distinct errors from burying the page. Each banner has a × to
   dismiss it. Errors the app already catches and reports itself (the #status line, the
   viewer's own messages) never reach here: only what nothing caught does.

   A CLASSIC script in ES2017, like compat.js and for the same reason: it must run on a
   browser too old for the modules, so loaded right after compat.js in every page head,
   before any module. It borrows compat.js's say() for its sentences (the corpus overlay
   can replace them under the error_* keys) and leaves to it the errors it explains
   better: a missing API on an old browser gets the amber "update your browser"
   sentence, not a raw red one.

   Exposes window.showErrorBanner(message) so app code can surface a caught error the
   same way.

   Adapted from neurarium's public/js/error-banner.js (per-site copy, see the
   diy-webapp-pref harmonization plan). Written by Claude Code (Opus 5.5). */
(function (g) {
  "use strict";
  var MAX_BANNERS = 6;
  // message -> { count, countEl }: a repeat bumps the counter, a dismiss frees it.
  var active = new Map();
  var container = null;

  function say(key, value) {
    var compat = g.__compat;
    var text = compat && compat.say ? compat.say(key) : key + " {0}";
    return String(text).replace("{0}", value);
  }

  function stack() {
    var doc = g.document;
    if (container) return container;
    if (!doc.body) return null;
    container = doc.createElement("div");
    container.id = "banners";
    doc.body.insertBefore(container, doc.body.firstChild);
    return container;
  }

  function showErrorBanner(message) {
    if (!message) return;
    message = String(message);
    var doc = g.document;
    var root = stack();
    if (!root) {
      // An error before <body> was parsed: show it as soon as the body exists.
      doc.addEventListener("DOMContentLoaded", function () { showErrorBanner(message); });
      return;
    }
    var existing = active.get(message);
    if (existing) {
      existing.count += 1;
      existing.countEl.textContent = " (×" + existing.count + ")";
      return;
    }
    if (active.size >= MAX_BANNERS) return;

    var banner = doc.createElement("div");
    banner.className = "error-banner";
    banner.setAttribute("role", "alert");
    var text = doc.createElement("span");
    text.textContent = message;
    var countEl = doc.createElement("span");
    var close = doc.createElement("button");
    close.type = "button";
    close.className = "banner-close";
    close.setAttribute("aria-label", say("error_close", ""));
    close.textContent = "×";
    close.addEventListener("click", function () {
      root.removeChild(banner);
      active.delete(message);
    });
    banner.appendChild(text);
    banner.appendChild(countEl);
    banner.appendChild(close);
    root.appendChild(banner);
    active.set(message, { count: 1, countEl: countEl });
  }

  function explained(error) {
    return Boolean(g.__compat && g.__compat.blames && g.__compat.blames(error));
  }

  // Uncaught script errors, plus failed <script>/<link> loads (capture phase, since
  // resource errors do not bubble). Images are left out: a page image the viewer could
  // not fetch is the viewer's to report. An element marked data-optional (the umami
  // tracker, often blocked by an ad blocker) handles its own absence.
  g.addEventListener("error", function (event) {
    var el = event.target;
    if (el && el !== g && el.tagName) {
      if (el.tagName !== "SCRIPT" && el.tagName !== "LINK") return;
      if (el.dataset && el.dataset.optional) return;
      showErrorBanner(say("error_load", el.src || el.href));
      return;
    }
    // "Script error." without a file is an opaque cross-origin error: nothing to show.
    if (!event.filename && event.message === "Script error.") return;
    if (explained(event.error || event.message)) return;
    var where = event.filename
      ? " (" + event.filename.split("/").pop() + ":" + (event.lineno || 0) + ")"
      : "";
    showErrorBanner(say("error_uncaught", (event.message || event.error) + where));
  }, true);

  // Promise rejections nothing caught (a failed fetch that was not awaited, say).
  g.addEventListener("unhandledrejection", function (event) {
    var reason = event.reason;
    if (explained(reason)) return;
    showErrorBanner(say("error_unhandled", (reason && (reason.message || String(reason))) || reason));
  });

  g.showErrorBanner = showErrorBanner;
})(globalThis);
