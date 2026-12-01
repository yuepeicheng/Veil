# Veil

A Chrome extension that blurs likely spoilers in IMDb user reviews before you
read them. The classifier runs inside the browser, so review text never leaves
your computer unless you choose to send a correction.

Status: **core built and tested; not yet published.** 
Why scoring runs in the service worker rather than a page Web Worker:
[docs/decisions.md](docs/decisions.md) D3.

## Results

The data is the [IMDb Spoiler Dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset):

All numbers below are measured. The full tables, including bootstrap intervals
and calibration, are in [docs/results/results.md](docs/results/results.md).

## Limits

- The dataset ends in January 2018. Newer films and slang are under-represented.
- Labels are self-reported, and the audit estimates that about a fifth are wrong. That limits every reported metric.
- The model reads words, not plot. It misses spoilers phrased without telltale words and blurs some reviews that only discuss endings in general.

## License

MIT, see [LICENSE](LICENSE).
