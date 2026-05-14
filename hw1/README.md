# HW1 — Multimodal Data Extraction

**Task:** Build a pipeline to extract and align three modalities from the [MAEC](https://github.com/GeminiLn/MAEC) earnings conference call dataset for predicting market reaction to earnings calls.

## The Dataset

- **Text**: Sentence-level transcripts from ~3,443 earnings calls (2015-2018)
- **Audio**: Acoustic features (pitch variability, intensity, jitter, shimmer, harmonics-to-noise ratio) per utterance
- **Financial targets**: Short-term post-call volatility and price direction from Yahoo Finance

The intuition: executives' tone, word choice, and prosody during earnings calls carry signal about company performance that isn't fully priced in. A multimodal model could capture what text-only sentiment analysis misses — a CFO who says "we're confident" but sounds uncertain, or hedging language paired with a steady voice.

## Data Quality Was the Hard Part

~50% of companies had been **delisted or acquired** since the dataset was published (Amedisys, Monsanto, etc.) — `yfinance` returned nothing. I also found `'--undefined--'` strings in acoustic features instead of floats, and an off-by-one alignment bug in my CSV parsing meant audio features were shifted by one row relative to transcript segments.

This wasn't a preprocessing annoyance — it forced a real design decision. I dropped the unlabelable companies, which cut the usable dataset roughly in half. That budget constraint shaped every modeling choice in HW2: it's why tensor fusion overfit, why late fusion beat early fusion, and why simple architectures outperformed expressive ones.

## What I Actually Took Away

The readings introduced a taxonomy of six multimodal challenges (representation, alignment, reasoning, generation, transference, quantification). The one that stuck was the distinction between **alignment** and **reasoning** — I had been conflating them. Alignment is structural: matching transcript sentence 47 to audio second 12.3. Reasoning is semantic: inferring that "we're confident" + nervous tone = hedging. You need to solve alignment *before* reasoning has any hope, but solving alignment alone gets you nothing.

The quantification challenge was also more subtle than I expected. MSE rewards magnitude accuracy but doesn't penalize directional errors (predicting +2% when the market moved -1% is worse than predicting -3%, but MSE disagrees). Accuracy on direction ignores confidence. Sharpe ratio is the most realistic but requires backtesting infrastructure I didn't have.

![t-SNE of multimodal features](imgs/input_distribution_tsne.png)

![Feature distributions across samples](imgs/data_distribution.png)
