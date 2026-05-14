# HW2 — Multimodal Fusion and Alignment

**Task:** Compare fusion strategies on the MAEC dataset (text + audio → financial prediction) and engage with two key papers on multimodal representation.

## Align Before Fuse

The paper's central claim — that you should align representations across modalities *before* fusing them — challenged my initial assumption that you could just concatenate features and let the model figure it out. The argument is that without explicit alignment, the model wastes capacity learning cross-modal correspondence instead of learning the downstream task.

In the earnings call context, this means: before combining text embeddings and audio features, you'd want the model to know that token 47 in the transcript corresponds to second 12.3 in the audio. Without that, the model sees two unrelated feature vectors and has to learn the correspondence from scratch (which is hard with 877 training samples!)

## The Platonic Representation Hypothesis

The hypothesis — that different modalities and models converge toward a shared statistical representation of reality — has a provocative implication: maybe you don't *need* multimodal training at all. If a text-only LLM and a vision model are converging toward the same representation, you could just use a linear projection between their embedding spaces.

I found this compelling but with limits. It likely holds for "concrete" concepts (objects, spatial relationships) where there's a clear physical ground truth. But for this domain — financial sentiment, prosodic hedging, market psychology — the mapping between modalities is much less platonic. A nervous vocal tremor doesn't have an obvious text-space analogue.

## Fusion Strategy Comparison

Tested on the MAEC financial dataset (877 training samples, text embeddings + audio features):

| Strategy | How It Works | Result |
|----------|-------------|--------|
| Early fusion | Concatenate raw features | 50.9% |
| Late fusion | Separate encoders, merge predictions | **57.3% (best)** |
| Tensor fusion | Outer product of representations | 54.6% |
| LMF | Low-rank multimodal factorization | 52.7% |

**Late fusion won** because the audio modality was extremely noisy (negative R-squared as a standalone predictor). Late fusion acts as an additive bottleneck — by compressing both text and audio into independent 32-dimensional representations before concatenating, the network can suppress noise from the weak audio encoder while preserving its useful modulating signals. When one modality is much noisier than the other, forcing early interaction hurts more than it helps.

**Tensor fusion** was the most interesting failure. The outer product captures multiplicative interactions (e.g., "confident tone + negative words = hedging"), but with ~900 training samples the expressiveness-to-data ratio was way off — it overfit.

In a separate problem, I also implemented **contrastive learning** (pulling matched text-audio pairs together, pushing mismatched ones apart). It achieved 93.4% R@1 retrieval accuracy — roughly 140x better than the random baseline of 0.1% — confirming the modality gap could be closed. But this was evaluated as an alignment task, not as a pretraining step for downstream prediction.

## What I Learned

The key insight was that **the right fusion strategy depends on the noise profile of your modalities**, not just how "related" they are. When one modality is much weaker, late fusion lets you suppress its noise while keeping its signal. Early fusion and tensor fusion amplify that noise instead. This isn't just an empirical finding — it follows from the information-theoretic structure of the problem.

![Convergence curves across fusion methods](imgs/convergence_curves.png)

![Fusion comparison](imgs/fusion_comparison.png)
