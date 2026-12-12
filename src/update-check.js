/* Reload onto the latest deploy when the page on screen is an older build.

   Pages and assets are served with Cache-Control: no-cache (docker/Caddyfile), so a
   fresh load is always current. A stale build reaches the screen only when the browser
   brings back a tab it kept (back/forward cache, a phone's frozen tab, an installed app
   brought to the front) without loading anything. So on load, when the tab becomes
   visible again, when it is restored from the back/forward cache and when the
   connection comes back, this fetches app-version.js past every cache and reloads if
   it names another version. Offline the fetch fails and the page keeps running.

   A reload keeps the view, since it lives in the URL (the question in ?q=, the
   document in view.html's query). One sessionStorage entry remembers the last attempt
   as {version, at}, so a server that keeps answering a version this tab cannot load
   never loops: the same version is retried only after RETRY_MS, or at once when the
   connection comes back. Never reloads while the guided tour runs (body.touring, set
   by tour.js); a later check picks it up.

   A classic script in ES2017 like compat.js, loaded in every page head after
   app-version.js (the version this tab runs) and site-config.js (the corpus id that
   prefixes the storage key, as in store.js). An unstaged src/ tree has no
   app-version.js, so there is nothing to compare and this does nothing.

   Adapted from neurarium's public/js/update-check.js (per-site copy, see the
   diy-webapp-pref harmonization plan). Written by Claude Code (Opus 5.5). */
(function (g) {
  "use strict";
  var TRIED_KEY = ((g.__SITE__ && g.__SITE__.id) || "justelesdocs") + ".update_tried";
  var MIN_INTERVAL_MS = 30000;
  var RETRY_MS = 10 * 60000;

  /** The version string an app-version.js body declares, or null. */
  function extractAppVersion(text) {
    var m = /__APP_VERSION__\s*=\s*["']([^"']+)["']/.exec(text || "");
    return m ? m[1] : null;
  }

  /** The stored last attempt {version, at}, or null when none or unreadable. */
  function readTried() {
    try {
      var v = JSON.parse(g.sessionStorage.getItem(TRIED_KEY));
      if (v && typeof v.version === "string") return { version: v.version, at: Number(v.at) || 0 };
    } catch (e) { /* storage blocked or garbage */ }
    return null;
  }

  /** Whether a tab running `local` should reload for `remote`. `force` (the connection
      just came back) retries the same version without waiting RETRY_MS. */
  function shouldReload(local, remote, tried, now, force) {
    if (!local || !remote || remote === local) return false;
    if (!tried || tried.version !== remote) return true;
    return force || now - tried.at >= RETRY_MS;
  }

  function touring() {
    var body = g.document.body;
    return Boolean(body && body.classList.contains("touring"));
  }

  var last = 0;
  function check(force) {
    var local = g.__APP_VERSION__;
    var now = Date.now();
    if (!local || (!force && now - last < MIN_INTERVAL_MS)) return Promise.resolve();
    last = now;
    return g.fetch("app-version.js", { cache: "no-store" })
      .then(function (res) { return res.ok ? res.text() : null; })
      .then(function (text) {
        var remote = extractAppVersion(text);
        if (!shouldReload(local, remote, readTried(), Date.now(), force) || touring()) return;
        try {
          g.sessionStorage.setItem(TRIED_KEY, JSON.stringify({ version: remote, at: Date.now() }));
        } catch (e) { /* storage blocked */ }
        g.location.reload();
      })
      .catch(function () { /* offline: keep the page as it is */ });
  }

  g.__updateCheck = { check: check, shouldReload: shouldReload, extractAppVersion: extractAppVersion };

  check(false);
  g.document.addEventListener("visibilitychange", function () {
    if (g.document.visibilityState === "visible") check(false);
  });
  g.addEventListener("pageshow", function (e) { if (e.persisted) { last = 0; check(false); } });
  g.addEventListener("online", function () { check(true); });
})(globalThis);
