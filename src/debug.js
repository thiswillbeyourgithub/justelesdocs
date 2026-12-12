/* Debug mode: `?debug=1` loads the eruda on-screen console (desktop and mobile).

   Without the flag this returns at once, so readers never download or expose a debug
   console; real failures still reach everyone through the red banners
   (error-banner.js). eruda is vendored same-origin (vendor/eruda/, see its VERSION) so
   no third-party script is pulled, and this loader is a file rather than an inline
   script so script-src stays 'self'. eruda injects <style> tags and a data: icon font,
   so docker/Caddyfile relaxes style-src and font-src for ?debug=1 responses only
   (scripts/dev_server.py does the same locally).

   The flag is read from the page's own URL, so it has to be on the page you want to
   inspect: /?debug=1, browse.html?debug=1, view.html?doc=...&debug=1. app.js edits the
   current URL when it records a search, so the flag survives one.

   A classic script loaded right after error-banner.js. The entry button is pinned to
   the top-right corner (eruda's panel covers the bottom on a phone) and re-pinned on
   resize, because eruda's own resize handler puts it back bottom-right.

   Adapted from justelesRCP's src/debug.js (per-site copy, see the diy-webapp-pref
   harmonization plan). Written by Claude Code (Opus 5.5). */
(function (g) {
  "use strict";
  try {
    if (new URLSearchParams(g.location.search).get("debug") !== "1") return;
  } catch (e) { return; }
  var s = g.document.createElement("script");
  s.src = "vendor/eruda/eruda.js";
  s.onload = function () {
    if (!g.eruda) return;
    g.eruda.init();
    var topRight = function () { g.eruda.position({ x: g.innerWidth - 50, y: 10 }); };
    topRight();
    g.addEventListener("resize", topRight);
  };
  g.document.head.appendChild(s);
})(globalThis);
