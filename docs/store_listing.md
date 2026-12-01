# Chrome Web Store checklist (M12)

Status of each item. Items marked **owner** need the project owner's account or judgement.

| Item | Status |
| --- | --- |
| Developer account ($5 one-time) | **owner** |
| Zip: `bash scripts/build_extension.sh` -> `dist/veil-extension.zip` | done (CI artifact too) |
| Privacy policy | `PRIVACY.md`; needs a public URL (e.g. the GitHub file link) **owner** |
| Single purpose statement | below |
| Permission justifications | below |
| Data usage disclosures | below |
| Screenshots (1280x800 or 640x400) | **owner** (`scripts/e2e_imdb.py` saves raw captures in `logs/`) |
| Small promo tile 440x280 | **owner** |
| Demo video (60 s) | **owner** |

## Short description (132 characters max)

Blurs likely spoilers in IMDb user reviews before you read them. Scoring runs on your device; review text never leaves your browser.

## Single purpose

Hide likely spoilers in IMDb user reviews until the user chooses to reveal them.

## Permission justifications

- **storage:** stores the user's settings (on/off, blur threshold, opt-in for sending corrections) and corrections the user makes, locally.
- **Content script on imdb.com/title/\*:** reads review text on IMDb title and review pages to score it on-device, and blurs reviews that look like spoilers. It runs on no other site.
- **No host permissions, no remote code.** The model is a JSON file inside the package.

## Data usage (Web Store privacy form)

- Collects: "Website content" only when the user clicks a correction button **and** has opted in; otherwise nothing leaves the device.
- Not sold, not used for advertising or creditworthiness, not transferred except to the Veil feedback server for model improvement.
