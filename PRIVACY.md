# Veil privacy policy

Last updated: 2026-11-29

Veil is a browser extension that blurs likely spoilers in IMDb user reviews.

## What Veil reads

On `imdb.com/title/*` pages, Veil reads the title and text of user reviews that
are displayed on the page, so it can score them.

## Where scoring happens

Scoring runs entirely inside your browser, in the extension's background
service worker, using a model file shipped with the extension. Review text is
not sent anywhere to be scored.

## What Veil stores

- **Settings** (on/off, blur threshold, whether corrections may be sent, the API
  address) in Chrome's sync storage, so they follow your Chrome profile.
- **Corrections you make** ("Spoiler?" / "Not a spoiler?"): the review text, the
  score Veil gave it, your answer, and the model version, stored locally in your
  browser (at most 200 entries).
- **Last-batch statistics** (counts and timing, no text), stored locally.

## What Veil sends, and when

Nothing, unless you turn on **"Send corrections to the Veil server"** in the
popup and enter a server address. After that, each time you click a correction
button, Veil sends that one review's text, its score, your answer, the model
version, and the word `imdb` to the server's `/feedback` endpoint. Veil never
sends page URLs, your IMDb account, cookies, browsing history, or any identifier.

The Veil server stores corrections in a database used only to retrain the
model. It does not log review text from any other request.

## Permissions

| Permission | Why |
| --- | --- |
| `storage` | Save your settings and local corrections. |
| Content script on `https://www.imdb.com/title/*` and `https://m.imdb.com/title/*` | Find and blur review text on IMDb title and review pages. No other sites. |

## Contact

Open an issue at https://github.com/yuepeicheng/Veil.
