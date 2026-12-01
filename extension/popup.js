// Veil popup: settings live in chrome.storage.sync; the content script reacts
// to changes through chrome.storage.onChanged. No network access here.

const $ = (id) => document.getElementById(id);

const enabledBox = $("enabled");
const slider = $("threshold");
const sliderValue = $("threshold-value");
const thresholdNote = $("threshold-note");
const resetButton = $("reset-threshold");
const sendBox = $("send-feedback");
const apiUrlInput = $("api-url");
const apiUrlError = $("api-url-error");

let modelThreshold = null;

/** Same rule as background.js: https only, no credentials, no trailing slash. */
function normaliseApiUrl(value) {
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

function showError(el, message) {
  el.textContent = message;
  el.hidden = !message;
}

function showThreshold(value, isDefault) {
  slider.value = String(value);
  sliderValue.textContent = Number(value).toFixed(2);
  thresholdNote.textContent = isDefault ? "Model default" : "Custom";
  resetButton.disabled = isDefault;
}

function showStats(lastStats) {
  if (!lastStats || !Number.isFinite(lastStats.ms) || !lastStats.scored) {
    $("last-stats").textContent = "No reviews scored yet";
    return;
  }
  const perReview = lastStats.ms / lastStats.scored;
  $("last-stats").textContent =
    `${lastStats.scored} reviews in ${lastStats.ms.toFixed(2)} ms ` +
    `(${perReview.toFixed(3)} ms/review), ${lastStats.blurred} blurred`;
}

function showQueue(queue) {
  $("queued").textContent = String(Array.isArray(queue) ? queue.length : 0);
}

function validateApiUrl() {
  const raw = apiUrlInput.value;
  if (raw.trim() === "") {
    showError(apiUrlError, sendBox.checked ? "Set an https URL, or corrections stay in this browser." : "");
    return null;
  }
  const url = normaliseApiUrl(raw);
  showError(apiUrlError, url ? "" : "The URL must start with https:// and contain no username or password.");
  return url;
}

async function load() {
  const [sync, local] = await Promise.all([
    chrome.storage.sync.get(["enabled", "threshold", "sendFeedback", "apiUrl"]),
    chrome.storage.local.get(["lastStats", "feedbackQueue"]),
  ]);
  enabledBox.checked = sync.enabled !== false;
  sendBox.checked = sync.sendFeedback === true;
  apiUrlInput.value = typeof sync.apiUrl === "string" ? sync.apiUrl : "";
  validateApiUrl();
  showStats(local.lastStats);
  showQueue(local.feedbackQueue);

  try {
    const config = await chrome.runtime.sendMessage({ type: "veil:getConfig" });
    if (!config || config.error) throw new Error(config ? config.error : "no response");
    modelThreshold = config.modelThreshold;
    $("model-version").textContent = config.modelVersion;
    showThreshold(config.threshold, typeof sync.threshold !== "number");
  } catch (error) {
    showError($("load-error"), `Could not load the model: ${error.message}`);
    $("model-version").textContent = "unavailable";
  }
}

enabledBox.addEventListener("change", () => {
  chrome.storage.sync.set({ enabled: enabledBox.checked });
});

slider.addEventListener("input", () => {
  sliderValue.textContent = Number(slider.value).toFixed(2);
});

slider.addEventListener("change", () => {
  const value = Number(slider.value);
  chrome.storage.sync.set({ threshold: value });
  showThreshold(value, false);
});

resetButton.addEventListener("click", async () => {
  await chrome.storage.sync.remove("threshold");
  if (modelThreshold !== null) showThreshold(modelThreshold, true);
});

sendBox.addEventListener("change", () => {
  chrome.storage.sync.set({ sendFeedback: sendBox.checked });
  validateApiUrl();
});

apiUrlInput.addEventListener("change", () => {
  const url = validateApiUrl();
  if (url !== null) {
    apiUrlInput.value = url;
    chrome.storage.sync.set({ apiUrl: url });
  } else if (apiUrlInput.value.trim() === "") {
    chrome.storage.sync.remove("apiUrl");
  }
});

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  if (changes.lastStats) showStats(changes.lastStats.newValue);
  if (changes.feedbackQueue) showQueue(changes.feedbackQueue.newValue);
});

load();
