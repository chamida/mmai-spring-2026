# HW4 — GRPO for Vision-Language Models

**Task:** Implement and train Group Relative Policy Optimization on ChartQA, then compare against the SFT model from HW3.

## The Experiment: G=2 vs G=4

The core question was how group size affects learning. I ran two configurations on `Qwen3-VL-2B-Instruct` with LoRA (rank 16, alpha 32), 500 ChartQA prompts, 100 steps:

| Parameter | Run 1 | Run 2 |
|-----------|-------|-------|
| NUM_GENERATIONS (G) | 2 | **4** |
| MAX_COMPLETION_LENGTH | 256 | **384** |

**Run 1 (G=2) produced zero learning.** Every step: `grad_norm=0.0`, `loss=0.0`, `reward_std=0.0`. With only 2 completions per prompt and a strong base model that already follows the `Answer:` format, both completions almost always got the same reward. The advantage formula `(r - mean(r)) / std(r)` collapsed to 0/0 = no gradient. The model didn't change at all in 100 steps.

**Run 2 (G=4) trained successfully**, but with an important caveat: **~60% of logged steps still had `reward_std=0.0`** — degenerate groups where all 4 completions got identical rewards. Real policy updates only happened on ~40 of the 100 steps. The model learned from a minority of its training batches.

```mermaid
graph LR
    A[Prompt] --> B[Sample G completions]
    B --> C{All rewards equal?}
    C -->|Yes ~60%| D[Zero gradient — wasted step]
    C -->|No ~40%| E[Normalize advantages]
    E --> F[Update policy]
```

## The Reward Trajectory

| Step | Reward | Accuracy | Format | reward_std | Loss |
|------|--------|----------|--------|------------|------|
| 1 | 1.50 | 0.50 | 1.00 | 0.577 | +0.226 |
| 5 | 1.75 | 0.75 | 1.00 | 0.500 | -0.124 |
| 25 | 0.25 | 0.00 | 0.25 | 0.500 | -0.233 |
| 49 | 1.75 | 0.75 | 1.00 | 0.500 | -0.170 |
| 97 | 2.00 | 1.00 | 1.00 | 0.000 | 0.000 |

**Step 25 was alarming**: reward collapsed to 0.25, format dropped to 25% — three of four completions failed to produce `Answer:`. The policy briefly drifted off the format rails under compounded updates. It recovered by the next logged step. This transient instability is exactly what the clip term in the GRPO objective is designed to prevent from becoming catastrophic.

**Format reward was generally saturated** (1.0 at most steps) since the base model already follows the `Answer:` format — with one notable exception at step 25 where it briefly collapsed. Most of the learning signal came from accuracy reward, which trended up noisily in the second half.

## Post-Training Evaluation (15 held-out images)

Raw accuracy: 7/15 = 46.7%. Corrected (flipping test_0001 from wrong to right since the benchmark label was wrong): **8/15 = 53.3%**. Format compliance: 93.3%.

The failure modes were revealing:

- **Numeric near-miss** (4 failures): 50 vs 69.04, 284.7 vs 287.66, 1.66 vs 0.9. The model reads a *plausible* value off the chart but gets the wrong one. The binary exact-match reward gives no partial credit, so the model never gets signal for being "close."
- **Semantic string mismatch** (1): The model answered "three" for a GT of "3" — semantically correct, but the reward function does literal string comparison. A reward-function artifact, not a model failure.
- **Genuine reading error** (1): test_0007 read three pie percentages as 55/30/6, which doesn't sum to 100. It misread a slice.
- **Length cap** (1): test_0011 over-reasoned through a currency conversion and got cut off at 384 tokens before emitting `Answer:`.

The numeric near-miss problem was the most important: **GRPO with binary exact-match reward can't teach approximate numerical reasoning.** "29.02" vs "29.0" returns zero reward, so the policy never receives useful signal for partially-correct answers. SFT doesn't have this problem — it gets a token-level gradient on every digit.

## Head-to-Head: SFT (HW3) vs GRPO (HW4)

Four test images overlapped between HW3 and HW4:

| Image | HW3 SFT | HW4 GRPO | Winner |
|-------|---------|----------|--------|
| test_0001 | 283 | 283 | tie |
| test_0002 | 186 | 186 | tie |
| test_0003 (entity) | Power Diversity | Others | **SFT** |
| test_0004 (arithmetic) | 3.15 | 3.25 | **GRPO** |

Tied 3/3, but **they win on different questions.** GRPO unlocked test_0004 by reinforcing step-by-step reasoning — exactly the CoT behavior that HW3's prompting experiments predicted would help. But GRPO *regressed* on test_0003 (entity matching) because ~40 productive gradient steps with binary reward isn't enough signal to override the base model's "pick the biggest bar" prior. SFT had 3 epochs of dense token-level supervision on entity name strings.

**Takeaway:** GRPO's value is behavioral shaping (reasoning structure); SFT's is exact-string supervision. They complement rather than replace each other — which is why the standard recipe is SFT first, GRPO on top.
