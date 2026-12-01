"""Measure how long review text is visible before Veil hides or clears it, on live IMDb.

For each review card, records (page-relative ms):
  appeared  - the card's body element entered the DOM
  hidden    - its computed filter first became blur(...)  (pending or blurred)
  decided   - it reached a final state (blurred / clear / error)
"exposure" = hidden - appeared for cards that were hidden in time, measured by polling
every 4 ms (browsers clamp nested timers to >= 4 ms), so that is the resolution.

Needs the debug Chrome from scripts/e2e_imdb.py with the extension already loaded.

    python scripts/measure_exposure.py [url ...]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_imdb import CDP, PORT, browser  # noqa: E402

PROBE = r"""
(() => {
  const t0 = performance.now();
  const seen = new Map();
  const BODY = '.ipc-list-card .ipc-html-content-inner-div';
  function tick() {
    for (const el of document.querySelectorAll(BODY)) {
      const card = el.closest('.ipc-list-card');
      if (!card || !card.closest('[data-testid="UserReviews"], [data-testid="featured-reviews-shoveler"]')) continue;
      let r = seen.get(el);
      if (!r) { r = {appeared: performance.now() - t0, hidden: null, decided: null, state: null}; seen.set(el, r); }
      if (r.hidden === null && getComputedStyle(el).filter.startsWith('blur')) r.hidden = performance.now() - t0;
      const s = card.dataset.veilState;
      if (r.decided === null && (s === 'blurred' || s === 'clear' || s === 'error')) {
        r.decided = performance.now() - t0; r.state = s;
      }
    }
  }
  // A 4 ms timer rather than requestAnimationFrame, which pauses in background tabs.
  setInterval(tick, 4);
  tick();
  window.__veilExposure = () => [...seen.values()];
})();
"""


def main() -> None:
    urls = sys.argv[1:] or ["https://www.imdb.com/title/tt0468569/reviews/", "https://www.imdb.com/title/tt0111161/"]
    b = browser()
    # An extension loaded over CDP lives only as long as the session that loaded it.
    b.call("Extensions.loadUnpacked", path=str(Path(__file__).resolve().parents[1] / "extension"))
    target = b.call("Target.createTarget", url="about:blank")["targetId"]
    ws = next(t["webSocketDebuggerUrl"] for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
              if t["id"] == target)
    page = CDP(ws)
    page.call("Page.enable")
    page.call("Page.addScriptToEvaluateOnNewDocument", source=PROBE)
    results = []
    for url in urls:
        page.call("Page.navigate", url=url)
        time.sleep(8)
        page.call("Runtime.evaluate", expression="window.scrollTo(0, document.body.scrollHeight/3)")
        time.sleep(5)
        res = page.call("Runtime.evaluate", expression="window.__veilExposure()", returnByValue=True)
        rows = res["result"]["value"]
        exposed = [r["hidden"] - r["appeared"] for r in rows if r["hidden"] is not None]
        never_hidden = [r for r in rows if r["hidden"] is None]
        results.append({"url": url, "cards": len(rows), "hidden_before_decision": len(exposed),
                        "max_exposure_ms": max(exposed) if exposed else None,
                        "never_hidden": len(never_hidden),
                        "never_hidden_states": [r["state"] for r in never_hidden],
                        "decided_after_appear_ms": [round(r["decided"] - r["appeared"], 1) for r in rows
                                                    if r["decided"] is not None]})
    b.call("Target.closeTarget", targetId=target)
    info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version"))
    out = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "browser": info["Browser"],
           "signed_in": False, "poll_interval_ms": 4, "pages": results}
    path = Path(__file__).resolve().parents[1] / "docs" / "results" / "extension_live_exposure.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
