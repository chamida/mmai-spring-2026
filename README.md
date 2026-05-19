# MMAI 2026 — Cerine Hamida

Semester portfolio for Modeling Multimodal AI (MAS.S60 / 6.S985), Spring 2026.

## Final Project

**RepoDesign** — a multimodal system that generates software implementation plans from codebase structure + architecture diagrams. We fine-tuned Qwen3-VL-235B with GRPO and a 6-component reward function, reaching 100% format compliance on both held-out and unseen-repo eval splits, and 0.67 raw F1 on created-file prediction across the 13 applicable held-out examples.

[Final project writeup and code](./final-project/)

## Homework

- [HW1 — Multimodal Data Extraction](./hw1/) : Built a pipeline to extract and align text, audio, and financial data from earnings conference calls (MAEC dataset)
- [HW2 — Multimodal Fusion](./hw2/) : Compared early, late, tensor, and attention fusion on financial prediction — late fusion won
- [HW3 — Multimodal LLMs](./hw3/) : Took Qwen2.5-VL from baseline through prompt engineering to LoRA fine-tuning on ChartQA
- [HW4 — GRPO for VLMs](./hw4/) : Implemented group relative policy optimization and ran controlled experiments on group size, reward sparsity, and SFT vs RL
- [HW5 — AI Agents](./hw5/) : Built an adversarial claim investigation agent with custom tools and structured multi-phase reasoning

## How My Thinking Evolved

The turning point was HW3→HW4. In HW3, I fine-tuned a VLM on ChartQA and got 70% accuracy — but the model couldn't solve `test_0004` (a subtraction problem) because SFT on answer-only data *trained away* the reasoning behavior that would have helped. The CoT prompt solved it; the fine-tuned model couldn't. That was the first time I saw a concrete case where imitation learning actively hurt a capability the base model had.

HW4 made this precise: GRPO unlocked `test_0004` by reinforcing step-by-step reasoning, but regressed on `test_0003` (entity matching) where SFT had 3 epochs of token-level supervision. They complement rather than substitute — which is why the standard recipe is SFT first, GRPO on top. The team didn't follow this recipe in the final project (went straight to GRPO, burned weeks on format compliance) and paid for it.

The other thread was learning to distrust metrics. HW1's delisted-ticker problem taught me that 50% of your data can be silently broken. The final project's `<|endoftext|>` bug taught me that a +74% eval improvement can come entirely from a stop-token parsing fix, not from model quality. Both cases looked like modeling problems until I looked at the data.
