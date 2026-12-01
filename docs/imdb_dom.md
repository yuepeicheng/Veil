# IMDb review DOM (inspected 2026-11-28)

Inspected with Chrome 158 on macOS, signed out, via the DevTools protocol.
Plain HTTP clients and headless Chrome get an AWS WAF challenge or a 403, so
inspection needs a real browser window.

## What a signed-out visitor sees

IMDb now shows only a handful of **featured reviews** to signed-out visitors.
The reviews page ends with *"Sign in to see all reviews. There are 12087 more
user reviews for this title."* The full, paginated list with "load more" is
only rendered for signed-in users. **The signed-in markup has not been
inspected yet** (needs a signed-in session).

### Title page: `https://www.imdb.com/title/tt0111161/`

```
section[data-testid="UserReviews"]
  div[data-testid="user-reviews-summary-shoveler"]       (horizontal carousel)
    div[data-testid="shoveler-items-container"]
      div.ipc-list-card                                  (one review card; clickable)
        div.review-date / span[aria-label^="Author rating"]
        div.ipc-title  > a > h4.ipc-title__text         (review title)
        div.ipc-html-content > div.ipc-html-content-inner-div   (review body)
```

### Reviews page: `https://www.imdb.com/title/tt0111161/reviews/`

Same card structure inside `div[data-testid="featured-reviews-shoveler"]`.

## Notes for the content script

- Class names like `sc-332178df-0` are build hashes and change on deploys. Use
  `data-testid` attributes and the `ipc-*` design-system classes only.
- `.ipc-html-content-inner-div` is also used for trivia, goofs, quotes, the
  editorial blurb, and the parental guide. Only treat it as a review body when
  it sits inside a known review container.
- Cards have `ipc-list-card--click`: a click anywhere opens the full review.
  Buttons injected into a card must call `stopPropagation()` and
  `preventDefault()`.
- The carousel renders all cards up front; the reviews list for signed-in
  users loads more on demand, so a `MutationObserver` is required.
- Selectors live in `extension/selectors.json` so a layout change is a config
  edit, not a code change.

## Signed-in list (unverified)

From IMDb's 2024 redesign, the full list used `article.user-review-item` with
the body in `.ipc-html-content-inner-div` and the title in `.ipc-title__text`.
These are in `selectors.json` as unverified candidates. Verify them while
signed in before relying on them.

## Live verification log

| Date | Browser | Signed in | Pages | Result |
| --- | --- | --- | --- | --- |
| 2026-11-29 | Chrome 158, macOS | no | title page and reviews page for tt0111161, tt0468569, tt1375666, tt0110912 | `title-page-featured` and `reviews-page-featured` matched 5 cards each; scored, blurred, Reveal worked without triggering the card's navigation. |

Run `scripts/e2e_imdb.py` (canary) and `scripts/measure_exposure.py` (time
before text is hidden) to repeat this. Both need a normal Chrome window
started with `--remote-debugging-port=9333 --enable-unsafe-extension-debugging`.
An extension loaded this way is unloaded when the DevTools session that loaded
it disconnects.
