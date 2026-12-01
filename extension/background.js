// Veil background service worker (MV3 module worker).
//
// Scoring runs here, off the page's main thread (docs/decisions.md D3). This is
// also the only file that touches the network: it fetches its own packaged
// files, and POSTs a correction to the Veil API only when the user clicked a
// feedback button AND opted in from the popup.
import { createScorer } from "./scorer.js";

const FEEDBACK_QUEUE_KEY = "feedbackQueue";
const FEEDBACK_QUEUE_CAP = 200;

// Memoised load of the model and selectors. A service worker can be stopped at
// any time; on wake this module re-runs and the promise is simply recreated.
let loaded = null;

async function fetchPackagedJson(path) {
  const response = await fetch(chrome.runtime.getURL(path));
  if (!response.ok) throw new Error(`could not load ${path}: HTTP ${response.status}`);
  return response.json();
}

function load() {
  if (loaded === null) {
    loaded = Promise.all([fetchPackagedJson("model/model.json"), fetchPackagedJson("selectors.json")])
      .then(([model, selectors]) => ({ scorer: createScorer(model), selectors }))
      .catch((error) => {
        loaded = null; // allow a retry on the next message
        throw error;
      });
  }
  return loaded;
}

function validThreshold(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

/** "https://host/path/" -> "https://host/path", or null unless https. */
export function normaliseApiUrl(value) {
  if (typeof value !== "string" || value.trim() === "") return null;
  let url;
  try {
    url = new URL(value.trim());
  } catch {
    return null;
  }
  if (url.protocol !== "https:" || url.username || url.password) return null;
  return url.href.replace(/\/+$/, "");
}

async function getConfig() {
  const [{ scorer, selectors }, sync] = await Promise.all([
    load(),
    chrome.storage.sync.get(["threshold", "enabled"]),
  ]);
  return {
    selectors,
    threshold: validThreshold(sync.threshold) ? sync.threshold : scorer.threshold,
    modelThreshold: scorer.threshold,
    enabled: sync.enabled !== false,
    modelVersion: scorer.modelVersion,
  };
}

async function scoreItems(items) {
  if (!Array.isArray(items)) throw new Error("items must be an array");
  const { scorer } = await load();
  const results = [];
  const start = performance.now();
  for (const item of items) {
    if (item === null || typeof item !== "object" || typeof item.text !== "string") continue;
    const { probability, topPhrases } = scorer.score(item.text);
    results.push({ key: item.key, probability, topPhrases });
  }
  const ms = performance.now() - start;
  return { results, ms };
}

async function queueLocally(entry) {
  const { [FEEDBACK_QUEUE_KEY]: existing } = await chrome.storage.local.get(FEEDBACK_QUEUE_KEY);
  const queue = Array.isArray(existing) ? existing : [];
  queue.push(entry);
  // Drop the oldest entries beyond the cap.
  await chrome.storage.local.set({ [FEEDBACK_QUEUE_KEY]: queue.slice(-FEEDBACK_QUEUE_CAP) });
}

async function sendFeedback(message) {
  if (typeof message.text !== "string" || typeof message.userLabel !== "boolean") {
    throw new Error("feedback needs text (string) and userLabel (boolean)");
  }
  // Field names follow POST /feedback in docs/api.md.
  const payload = {
    text: message.text,
    predicted_probability: Number.isFinite(message.predictedProbability) ? message.predictedProbability : null,
    user_label: message.userLabel,
    model_version: typeof message.modelVersion === "string" ? message.modelVersion : null,
    source: "imdb",
  };
  const sync = await chrome.storage.sync.get(["sendFeedback", "apiUrl"]);
  const apiUrl = normaliseApiUrl(sync.apiUrl);
  if (sync.sendFeedback === true && apiUrl !== null) {
    try {
      const response = await fetch(`${apiUrl}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        credentials: "omit",
      });
      if (response.ok) return { status: "sent" };
      console.warn(`[Veil] feedback POST failed: HTTP ${response.status}; stored locally`);
    } catch (error) {
      console.warn(`[Veil] feedback POST failed: ${error}; stored locally`);
    }
  }
  await queueLocally({ ...payload, queued_at: new Date().toISOString() });
  return { status: "stored_locally" };
}

async function storeStats(message) {
  const lastStats = {
    scored: Number(message.scored) || 0,
    blurred: Number(message.blurred) || 0,
    ms: Number.isFinite(message.ms) ? message.ms : null,
    at: new Date().toISOString(),
  };
  await chrome.storage.local.set({ lastStats });
  return { ok: true };
}

const handlers = {
  "veil:getConfig": () => getConfig(),
  "veil:score": (message) => scoreItems(message.items),
  "veil:feedback": (message) => sendFeedback(message),
  "veil:stats": (message) => storeStats(message),
};

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  // Only our own content scripts and popup may talk to the worker.
  if (sender.id !== chrome.runtime.id) return false;
  const handler = message && handlers[message.type];
  if (!handler) return false;
  handler(message).then(
    (result) => sendResponse(result),
    (error) => {
      console.warn(`[Veil] ${message.type} failed:`, error);
      sendResponse({ error: String(error && error.message ? error.message : error) });
    },
  );
  return true; // keep the channel open for the async sendResponse
});
