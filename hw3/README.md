# HW3 — Multimodal LLMs (ChartQA)

**Task:** Take a vision-language model from baseline inference through prompt engineering to LoRA fine-tuning on the [ChartQA](https://arxiv.org/abs/2203.10244) dataset — learning what each layer of intervention actually buys you.

## Dataset

ChartQA: 30,219 chart images with question-answer pairs (bar charts, line plots, pie charts, scatter plots). 80/20 random split → 24,176 train / 6,043 test. The charts come from real-world sources, so visual quality varies — some have tiny labels, overlapping legends, or unusual color schemes.

## Baseline: What Does the Model Know Out of the Box?

`Qwen2.5-VL-3B-Instruct` with no system prompt, 4 test images:

| Image | Question | Model Output | GT | Correct? |
|-------|----------|--------------|----|----------|
| test_0001 | Value of packaged organic beverages market in US, 2014? | 283 | 283 | Yes |
| test_0002 | How many outlet stores did Crocs have in 2020? | 186 | 186 | Yes |
| test_0003 | Biggest market share car dealer, China 2009? | SCAS (83%) — verbose | Power Diversity | No |
| test_0004 | Difference in female/male life expectancy at birth, 2011? | 3.15 | 3.25 | No |

2/4 correct. The model reads directly-labeled values well but hallucinates entity names (test_0003) and makes small arithmetic errors (test_0004).

![test_0003: China car dealer market share — the model hallucinated "SCAS (83%)" instead of reading the correct answer "Power Diversity (3%)"](imgs/test_0003_china_dealers.jpg)

**A fun catch:** The dataset's ground-truth for test_0001 is listed as 296.4, but the actual chart bar reads 283. The model was right; the benchmark label was wrong. Reminder that ground-truth labels should be spot-checked.

## Prompt Engineering: Surprising Nonlinearities

Four strategies tested against baseline:

| Image | Baseline | Format | Few-Shot | CoT | CoT+256tok |
|-------|----------|--------|----------|-----|------------|
| test_0003 | SCAS/verbose | Power Diversity | Others | Others | Others |
| test_0004 | 3.15 | 3.15 | 3.15 | 3.25* | 3.25 |

*\*CoT correctly derived 75.27 - 72.02 = 3.25, but was truncated at the default 128-token budget before emitting the answer.*

**Format restriction** fixed test_0003 — just telling the model "answer concisely" suppressed the verbose hallucination. The model could read the chart correctly; it was generating an unhelpful elaborate response that substituted the most visually prominent element.

**Few-shot examples** actually *hurt* test_0003 — the examples biased the model toward reporting the largest category ("Others"), overriding correct visual reading. Few-shot can introduce unexpected biases if examples aren't carefully chosen.

**Chain-of-thought** fixed test_0004 — by forcing step-by-step reasoning (read female value, read male value, subtract), the model arrived at the correct 3.25. But only with a 256-token budget; at 128, the reasoning was truncated mid-calculation.

**Key takeaway:** Prompt engineering is most effective when the error is in *reasoning* or *output format*, not in visual perception. You can't prompt your way past the model genuinely misreading a chart.

(These are results on 4 diagnostic images chosen to probe different failure modes. The full test set evaluation is in the fine-tuning section below.)

## LoRA Fine-Tuning: The SFT Lesson

Due to compute constraints, trained on only 10% of data (2,176 samples). Configuration: LoRA rank 4, alpha 8, targeting attention projections (q/k/v/o_proj), 3 epochs, lr=1e-4.

**Result on full test set:** 70% accuracy. Fine-tuning fixed the hardest baseline failure — test_0003 went from hallucinated "SCAS" to correct "Power Diversity." No regressions on previously correct answers.

But test_0004 (the arithmetic question) remained stuck at 3.15. The reason is subtle: **SFT on answer-only data reinforces the habit of skipping straight to an output.** The training data is short, direct answers — no intermediate reasoning. So fine-tuning actually makes the model *less* likely to reason through multi-step questions, because it's been optimized to pattern-match to an answer immediately. The CoT prompt was the only approach that solved test_0004, and fine-tuning pushes the model away from that behavior.

This became the key conceptual foundation for the rest of the course: **SFT teaches what a good answer looks like (format, structure, domain knowledge), but it can't teach the model to discriminate between good and bad outputs.** That required RL (HW4).

## What I Learned

The progression baseline → prompts → SFT maps cleanly onto a hierarchy of intervention:
1. **Prompts** reshape the output distribution without changing the model
2. **SFT** shifts the distribution toward a target format/domain
3. Neither teaches *quality discrimination* — that needs reward-based learning

The SFT-then-GRPO insight from this homework directly informed the final project: I should have started with one epoch of SFT to get format compliance, then used GRPO to optimize for quality. Instead I went straight to GRPO and burned weeks on format compliance issues.
