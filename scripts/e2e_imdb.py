"""Manual canary: load the unpacked extension into a real Chrome and check live IMDb.

IMDb blocks headless browsers (AWS WAF), so this drives a normal Chrome window
over the DevTools protocol. Start Chrome first with a throwaway profile:

    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \\
        --remote-debugging-port=9333 --user-data-dir=/tmp/veil-chrome \\
        --enable-unsafe-extension-debugging --no-first-run about:blank

Then:

    python scripts/e2e_imdb.py [https://www.imdb.com/title/tt0111161/reviews/ ...]

It prints, per page: cards found, cards scored, cards blurred, the extension's
own logged latency, and saves a screenshot to logs/. Needs websocket-client
(installed with jupyter). This is a canary to run by hand, not a CI test.
"""

from __future__ import annotations

import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import websocket

PORT = 9333
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URLS = [
    "https://www.imdb.com/title/tt0111161/",
    "https://www.imdb.com/title/tt0111161/reviews/",
    "https://www.imdb.com/title/tt0468569/reviews/",
]


class CDP:
    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self.next_id = 0
        self.events: list[dict] = []

    def call(self, method: str, **params) -> dict:
        self.next_id += 1
        my_id = self.next_id
        self.ws.send(json.dumps({"id": my_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)


def browser() -> CDP:
    info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version"))
    return CDP(info["webSocketDebuggerUrl"])


def main() -> None:
    urls = sys.argv[1:] or DEFAULT_URLS
    b = browser()
    ext_id = b.call("Extensions.loadUnpacked", path=str(ROOT / "extension"))["id"]
    print(f"loaded extension {ext_id}")
    target = b.call("Target.createTarget", url="about:blank")["targetId"]
    page_ws = next(t["webSocketDebuggerUrl"] for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                   if t["id"] == target)
    page = CDP(page_ws)
    page.call("Runtime.enable")
    page.call("Page.enable")
    (ROOT / "logs").mkdir(exist_ok=True)
    for n, url in enumerate(urls):
        page.events.clear()
        page.call("Page.navigate", url=url)
        time.sleep(10)
        # Scroll so lazily rendered sections (title-page reviews) mount.
        page.call("Runtime.evaluate", expression="window.scrollTo(0, document.body.scrollHeight/3)")
        time.sleep(4)
        state = page.call("Runtime.evaluate", returnByValue=True, expression="""(() => ({
            title: document.title,
            cards: document.querySelectorAll('[data-veil-state]').length,
            states: [...document.querySelectorAll('[data-veil-state]')].map(e => e.dataset.veilState),
            scored: document.documentElement.dataset.veilScored || null,
            overlays: document.querySelectorAll('.veil-overlay').length,
        }))()""")["result"]["value"]
        page.call("Runtime.evaluate", expression="""(() => {
            const el = document.querySelector('[data-veil-state]');
            if (el) el.scrollIntoView({block: 'center'});
        })()""")
        time.sleep(1)
        logs = []
        for ev in page.events:
            if ev.get("method") == "Runtime.consoleAPICalled":
                text = " ".join(str(a.get("value", "")) for a in ev["params"]["args"])
                if "[Veil]" in text:
                    logs.append(text)
        shot = page.call("Page.captureScreenshot", format="png")["data"]
        out = ROOT / "logs" / f"e2e_{n}.png"
        out.write_bytes(base64.b64decode(shot))
        print(json.dumps({"url": url, **state, "veil_console": logs, "screenshot": str(out)}, indent=1))


if __name__ == "__main__":
    main()
