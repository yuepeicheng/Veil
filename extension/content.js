// Veil content script (classic script, runs at document_start on IMDb title pages).
//
// Finds review cards using selectors.json, asks the background service worker
// to score them, and blurs likely spoilers. Review text is only ever sent to the
// extension's own service worker; this file never touches the network.
//
// Failsafe rule: text must never stay hidden because of a bug. Every path that
// can fail ends by un-hiding the affected cards and logging a console.warn.
(() => {
  "use strict";

  if (globalThis.__veilContentLoaded) return;
  globalThis.__veilContentLoaded = true;

  if (typeof chrome === "undefined" || !chrome.runtime || !chrome.runtime.sendMessage) {
    console.warn("[Veil] chrome.runtime is unavailable; not running");
    return;
  }

  const TIMEOUT_MS = 5000; // failsafe for config and scoring round-trips
  const NO_MATCH_DELAY_MS = 5000;
  const SCAN_DELAY_MS = 100;
  const BLUR = "blur(6px)";

  // data-veil-state values on a card:
  //   (none)   matched by the early style, not processed yet -> hidden
  //   pending  text extracted, waiting for a score         -> hidden
  //   blurred  probability >= threshold                     -> hidden + overlay
  //   revealed user clicked Reveal                          -> visible + phrases
  //   clear    probability < threshold                      -> visible + "Spoiler?"
  //   empty    no title or body text found                  -> visible
  //   error    scoring failed or timed out                  -> visible
  const HANDLED = new Set(["blurred", "revealed", "clear", "error"]);

  let enabled = true;
  let threshold = 0.5;
  let modelThreshold = 0.5;
  let modelVersion = "";
  let containers = []; // active selector containers
  let fallback = null;
  let matchedAny = false;
  let pendingStyle = null;
  let observer = null;
  let scanTimer = null;
  let scoredTotal = 0;

  const cache = new Map(); // cyrb53(text) -> {probability, topPhrases}
  const inflight = new Set(); // keys currently being scored
  const cards = new Set(); // cards we have touched (pruned when disconnected)
  let info = new WeakMap(); // card -> {key, text, container, feedback}
  const counted = new WeakSet(); // cards already included in scoredTotal

  // ---------------------------------------------------------------- helpers

  /** Same as compose() in scorer.js / preprocess.py (docs/tokenizer.md step 1). */
  function compose(title, body) {
    return (title ?? "") + "\n" + (body ?? "");
  }

  /** cyrb53: fast 53-bit string hash (public domain, bryc). */
  function cyrb53(str, seed = 0) {
    let h1 = 0xdeadbeef ^ seed;
    let h2 = 0x41c6ce57 ^ seed;
    for (let i = 0; i < str.length; i++) {
      const ch = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ ch, 2654435761);
      h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
    h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
    h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return 4294967296 * (2097151 & h2) + (h1 >>> 0);
  }

  function send(message) {
    return new Promise((resolve, reject) => {
      try {
        chrome.runtime.sendMessage(message, (response) => {
          const error = chrome.runtime.lastError;
          if (error) reject(new Error(error.message));
          else if (!response) reject(new Error("no response from the background worker"));
          else if (response.error) reject(new Error(response.error));
          else resolve(response);
        });
      } catch (error) {
        reject(error); // e.g. "Extension context invalidated" after an update
      }
    });
  }

  function withTimeout(promise, ms, what) {
    let timer;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${what} took over ${ms} ms`)), ms);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
  }

  function validThreshold(value) {
    return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
  }

  function validContainer(c) {
    return c && typeof c.card === "string" && typeof c.title === "string" && typeof c.body === "string";
  }

  function textOf(el) {
    if (!el) return "";
    const inner = el.innerText;
    return typeof inner === "string" && inner !== "" ? inner : el.textContent || "";
  }

  function stop(event) {
    event.preventDefault();
    event.stopPropagation();
  }

  /** Swallow pointer and click events so IMDb's clickable card does not navigate. */
  function swallowPointer(el) {
    for (const type of ["click", "mousedown", "mouseup", "pointerdown", "pointerup"]) {
      el.addEventListener(type, stop);
    }
  }

  // Run DOM changes without our own mutations re-triggering a scan. Records
  // queued before we start may be IMDb's, so they schedule a scan.
  function quietly(fn) {
    if (observer && observer.takeRecords().length > 0) scheduleScan();
    try {
      fn();
    } finally {
      if (observer) observer.takeRecords();
    }
  }

  // ------------------------------------------------------- hide before read

  // As soon as the selectors are known, hide the title and body of every card
  // that has not been processed yet, so text is never readable before scoring.
  function installPendingStyle() {
    if (!pendingStyle) {
      pendingStyle = document.createElement("style");
      pendingStyle.className = "veil-pending-style";
    }
    const rules = containers.map((c) => {
      const targets = `:is(${c.title}, ${c.body})`;
      return (
        `:is(${c.card}):not([data-veil-state]) ${targets},` +
        `:is(${c.card})[data-veil-state="pending"] ${targets},` +
        `:is(${c.card})[data-veil-state="blurred"] ${targets}` +
        `{filter:${BLUR} !important;user-select:none !important;pointer-events:none !important;}`
      );
    });
    pendingStyle.textContent = rules.join("\n");
    if (!pendingStyle.isConnected) (document.head || document.documentElement).appendChild(pendingStyle);
  }

  function removePendingStyle() {
    if (pendingStyle) pendingStyle.remove();
  }

  // ------------------------------------------------------------- rendering

  function targetsOf(card, container) {
    const out = [];
    for (const selector of [container.title, container.body]) {
      try {
        out.push(...card.querySelectorAll(selector));
      } catch {
        // invalid selector in config; ignore it
      }
    }
    return out;
  }

  function removeUi(card) {
    for (const el of card.querySelectorAll(":scope > .veil-ui")) el.remove();
  }

  function setHidden(card, container, hidden) {
    for (const el of targetsOf(card, container)) {
      el.classList.add("veil-target");
      if (hidden) {
        if (!el.hasAttribute("aria-hidden")) {
          el.setAttribute("aria-hidden", "true");
          el.setAttribute("data-veil-aria", "1");
        }
      } else if (el.getAttribute("data-veil-aria") === "1") {
        el.removeAttribute("aria-hidden");
        el.removeAttribute("data-veil-aria");
      }
    }
  }

  function makeButton(label, ariaLabel, onActivate, extraClass = "") {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `veil-btn ${extraClass}`.trim();
    button.textContent = label;
    button.setAttribute("aria-label", ariaLabel);
    let fired = false;
    const fire = () => {
      if (fired) return;
      fired = true;
      onActivate();
    };
    for (const type of ["mousedown", "mouseup", "pointerdown", "pointerup"]) button.addEventListener(type, stop);
    button.addEventListener("click", (event) => {
      stop(event);
      fire();
    });
    // Enter and Space are handled here because preventDefault() on keydown
    // also cancels the browser's own click synthesis.
    button.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        stop(event);
        fire();
      }
    });
    button.addEventListener("keyup", (event) => {
      if (event.key === "Enter" || event.key === " ") stop(event);
    });
    return button;
  }

  function feedbackControl(card, userLabel, label, ariaLabel) {
    const meta = info.get(card);
    if (meta.feedback === "sent") {
      const thanks = document.createElement("span");
      thanks.className = "veil-thanks";
      thanks.textContent = "Thanks";
      thanks.setAttribute("role", "status");
      return thanks;
    }
    return makeButton(label, ariaLabel, () => sendFeedback(card, userLabel), "veil-btn--small");
  }

  function render(card) {
    const meta = info.get(card);
    if (!meta) return;
    const state = card.dataset.veilState;
    const result = cache.get(meta.key);
    removeUi(card);
    setHidden(card, meta.container, state === "blurred" || state === "pending");

    if (state === "blurred") {
      const overlay = document.createElement("div");
      overlay.className = "veil-ui veil-overlay";
      overlay.setAttribute("role", "group");
      overlay.setAttribute("aria-label", "Veil: possible spoiler hidden");
      swallowPointer(overlay);
      const label = document.createElement("span");
      label.className = "veil-label";
      label.textContent = "Possible spoiler";
      overlay.append(label, makeButton("Reveal", "Reveal possible spoiler", () => reveal(card)));
      card.appendChild(overlay);
    } else if (state === "revealed" || state === "clear") {
      const bar = document.createElement("div");
      bar.className = "veil-ui veil-bar";
      swallowPointer(bar);
      if (state === "revealed") {
        // Phrases can themselves be spoilers, so they appear only after Reveal.
        const flagged = document.createElement("span");
        flagged.className = "veil-flagged";
        const phrases = result && result.topPhrases.length ? result.topPhrases.join(", ") : "no single phrase";
        flagged.textContent = `Flagged for: ${phrases}`;
        bar.append(flagged, feedbackControl(card, false, "Not a spoiler?", "Report: this review is not a spoiler"));
      } else {
        bar.append(feedbackControl(card, true, "Spoiler?", "Report: this review contains a spoiler"));
      }
      card.appendChild(bar);
    }
  }

  /** Re-render if IMDb's own re-render removed our UI. */
  function ensureUi(card) {
    const state = card.dataset.veilState;
    const meta = info.get(card);
    if (!meta) return;
    const needsOverlay = state === "blurred" && !card.querySelector(":scope > .veil-overlay");
    const needsBar = (state === "revealed" || state === "clear") && !card.querySelector(":scope > .veil-bar");
    if (needsOverlay || needsBar) render(card);
  }

  function decide(card) {
    const meta = info.get(card);
    const result = meta && cache.get(meta.key);
    if (!result) return;
    const spoiler = result.probability >= threshold;
    const state = card.dataset.veilState;
    if (state === "revealed" && spoiler) return; // the user already chose to read it
    card.dataset.veilState = spoiler ? "blurred" : "clear";
    if (!counted.has(card)) {
      counted.add(card);
      scoredTotal += 1;
    }
    render(card);
  }

  function updateScoredCount() {
    document.documentElement.dataset.veilScored = String(scoredTotal);
  }

  function reveal(card) {
    quietly(() => {
      card.dataset.veilState = "revealed";
      render(card);
    });
    const next = card.querySelector(":scope > .veil-bar .veil-btn");
    if (next) next.focus({ preventScroll: true });
  }

  async function sendFeedback(card, userLabel) {
    const meta = info.get(card);
    const result = meta && cache.get(meta.key);
    if (!meta || !result) return;
    try {
      await send({
        type: "veil:feedback",
        text: meta.text,
        predictedProbability: result.probability,
        userLabel,
        modelVersion,
      });
      meta.feedback = "sent";
    } catch (error) {
      console.warn(`[Veil] feedback failed: ${error.message}`);
    }
    if (card.isConnected) quietly(() => render(card));
  }

  function failCards(keys, reason) {
    console.warn(`[Veil] ${reason}; showing those reviews unblurred`);
    quietly(() => {
      for (const card of cards) {
        const meta = info.get(card);
        if (card.dataset.veilState === "pending" && meta && (!keys || keys.has(meta.key))) {
          card.dataset.veilState = "error";
          render(card);
        }
      }
    });
  }

  function cleanCard(card) {
    const meta = info.get(card);
    removeUi(card);
    if (meta) setHidden(card, meta.container, false);
    for (const el of card.querySelectorAll(".veil-target")) el.classList.remove("veil-target");
    card.classList.remove("veil-card");
    delete card.dataset.veilState;
  }

  // ------------------------------------------------------------ scanning

  function findCards() {
    const found = [];
    const seen = new Set();
    for (const container of containers) {
      let list;
      try {
        list = document.querySelectorAll(container.card);
      } catch {
        continue; // invalid selector in config
      }
      for (const card of list) {
        if (seen.has(card)) continue;
        seen.add(card);
        found.push([card, container]);
      }
    }
    return found;
  }

  function scan() {
    if (!enabled) return;
    for (const card of cards) if (!card.isConnected) cards.delete(card);

    const batch = new Map(); // key -> text
    for (const [card, container] of findCards()) {
      matchedAny = true;
      const state = card.dataset.veilState;
      if (HANDLED.has(state) || state === "pending") {
        ensureUi(card);
        continue;
      }
      try {
        const titleEl = card.querySelector(container.title);
        const bodyEl = card.querySelector(container.body);
        const title = textOf(titleEl);
        const body = textOf(bodyEl);
        card.classList.add("veil-card");
        if (title.trim() === "" && body.trim() === "") {
          card.dataset.veilState = "empty"; // re-checked on the next scan
          continue;
        }
        const text = compose(title, body);
        const key = cyrb53(text);
        info.set(card, { key, text, container, feedback: null });
        cards.add(card);
        if (cache.has(key)) {
          decide(card);
        } else {
          card.dataset.veilState = "pending";
          setHidden(card, container, true);
          if (!inflight.has(key)) batch.set(key, text);
        }
      } catch (error) {
        console.warn(`[Veil] could not process a review card: ${error.message}`);
        card.dataset.veilState = "error";
      }
    }
    updateScoredCount();
    if (batch.size > 0) scoreBatch(batch);
  }

  function scheduleScan() {
    if (scanTimer !== null) return;
    scanTimer = setTimeout(() => {
      scanTimer = null;
      safeScan();
    }, SCAN_DELAY_MS);
  }

  function safeScan() {
    try {
      quietly(scan);
    } catch (error) {
      // A bug in scan must not leave text hidden: drop the early style and
      // un-hide everything that is waiting.
      removePendingStyle();
      failCards(null, `scan failed (${error.message})`);
    }
  }

  async function scoreBatch(batch) {
    const keys = new Set(batch.keys());
    for (const key of keys) inflight.add(key);
    const items = Array.from(batch, ([key, text]) => ({ key, text }));
    // Results that arrive after the timeout still go into the cache, and cards
    // that the failsafe un-hid are re-decided: a late blur is better than none.
    let timedOut = false;
    const request = send({ type: "veil:score", items }).then((response) => {
      for (const r of response.results) {
        cache.set(r.key, { probability: r.probability, topPhrases: r.topPhrases });
      }
      if (timedOut && enabled) {
        quietly(() => {
          for (const card of cards) {
            const meta = info.get(card);
            if (card.dataset.veilState === "error" && meta && keys.has(meta.key)) decide(card);
          }
          updateScoredCount();
        });
        console.info(`[Veil] late scores applied to ${response.results.length} reviews`);
      }
      return response;
    });
    try {
      const response = await withTimeout(request, TIMEOUT_MS, "scoring");
      let blurred = 0;
      quietly(() => {
        for (const card of cards) {
          const meta = info.get(card);
          if (card.dataset.veilState !== "pending" || !meta || !keys.has(meta.key)) continue;
          if (!enabled) continue;
          decide(card);
          if (card.dataset.veilState === "blurred") blurred += 1;
        }
        updateScoredCount();
      });
      const n = response.results.length;
      const ms = Number.isFinite(response.ms) ? response.ms : 0;
      const perReview = n > 0 ? ms / n : 0;
      console.info(`[Veil] scored ${n} reviews in ${ms.toFixed(2)} ms (${perReview.toFixed(3)} ms/review)`);
      send({ type: "veil:stats", scored: n, blurred, ms }).catch(() => {});
    } catch (error) {
      timedOut = true;
      failCards(keys, `scoring failed (${error.message})`);
    } finally {
      for (const key of keys) inflight.delete(key);
      // Anything still pending for these keys has no result: never leave it hidden.
      const orphaned = [...cards].some((card) => {
        const meta = info.get(card);
        return card.dataset.veilState === "pending" && meta && keys.has(meta.key) && !cache.has(meta.key);
      });
      if (orphaned) failCards(keys, "some reviews got no score");
    }
  }

  // --------------------------------------------------------- settings

  function reapply() {
    quietly(() => {
      for (const card of cards) {
        const state = card.dataset.veilState;
        if (card.isConnected && (state === "blurred" || state === "clear" || state === "revealed")) decide(card);
      }
      updateScoredCount();
    });
  }

  function disable() {
    removePendingStyle();
    quietly(() => {
      for (const card of cards) cleanCard(card);
      for (const card of document.querySelectorAll(".veil-card, [data-veil-state]")) cleanCard(card);
    });
    cards.clear();
    info = new WeakMap();
  }

  function enable() {
    installPendingStyle();
    safeScan();
  }

  function onStorageChanged(changes, area) {
    if (area !== "sync") return;
    if ("enabled" in changes) {
      const next = changes.enabled.newValue !== false;
      if (next !== enabled) {
        enabled = next;
        if (enabled) enable();
        else disable();
      }
    }
    if ("threshold" in changes) {
      const value = changes.threshold.newValue;
      threshold = validThreshold(value) ? value : modelThreshold;
      if (enabled) reapply();
    }
  }

  // ------------------------------------------------------------- startup

  function checkForMatches() {
    if (matchedAny || !enabled) return;
    const looksLikeReviews =
      location.pathname.includes("/reviews") || document.querySelector('section[data-testid="UserReviews"]');
    if (!looksLikeReviews) return;
    console.warn("[Veil] no review elements matched; selectors may be out of date");
    if (fallback && !containers.includes(fallback)) {
      containers = [...containers, fallback];
      installPendingStyle();
      safeScan();
    }
  }

  function onReady() {
    scheduleScan();
    setTimeout(checkForMatches, NO_MATCH_DELAY_MS);
  }

  async function init() {
    let config;
    try {
      config = await withTimeout(send({ type: "veil:getConfig" }), TIMEOUT_MS, "loading the config");
    } catch (error) {
      console.warn(`[Veil] ${error.message}; reviews will not be blurred`);
      return;
    }
    const selectors = config.selectors || {};
    containers = Array.isArray(selectors.containers) ? selectors.containers.filter(validContainer) : [];
    fallback = validContainer(selectors.fallback) ? selectors.fallback : null;
    modelThreshold = validThreshold(config.modelThreshold) ? config.modelThreshold : 0.5;
    threshold = validThreshold(config.threshold) ? config.threshold : modelThreshold;
    modelVersion = typeof config.modelVersion === "string" ? config.modelVersion : "";
    enabled = config.enabled !== false;

    chrome.storage.onChanged.addListener(onStorageChanged);
    observer = new MutationObserver(() => scheduleScan());
    observer.observe(document.documentElement, { childList: true, subtree: true });

    if (enabled) {
      installPendingStyle();
      safeScan();
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", onReady, { once: true });
    } else {
      onReady();
    }
  }

  init();
})();
