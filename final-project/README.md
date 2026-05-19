# Final Project: RepoDesign

**Codebase-aware multimodal system design planning** — given a codebase analysis, architecture diagrams, and a feature spec, generate a structured implementation plan.

## The Problem

Software architects spend significant time understanding existing codebases before designing new features. Existing AI tools generate code but don't produce architecture-level implementation plans that account for codebase structure, scale requirements, and existing patterns.

RepoDesign takes three inputs — Repo IR (extracted codebase structure), architecture diagrams (Mermaid ER/API route flowcharts), and a feature spec — and produces a JSON plan with architecture decisions, implementation tickets (with `files_to_modify` and `files_to_create`), and an implementation summary.

## The Journey: What Worked, What Didn't, and What We Learned

This project went through several distinct phases. The progression wasn't linear — we hit walls, misdiagnosed problems, and had to backtrack multiple times. Here's the honest timeline.

---

### Phase 1: Foundation (Weeks 1-4)

Built the extraction pipeline (Repo IR schemas, file manifest extraction, API route/data model parsing) and the initial training setup with Tinker SDK. The first attempt used a **Repo Grounding Score (RGS) + LLM-as-judge** reward system.

**What happened:** 21 W&B runs. Only 7 finished — 14 crashed. Of those 7, rewards consistently *declined* during training across all phases. The model was getting worse, not better.

**Early failed diagnosis (honest mistake):** We initially attributed the failures to 5 different root causes and proposed fixes for all of them. During our check-in, several of these diagnoses were called out as wrong — in particular, we'd flagged the candidate file list as "answer leakage" and proposed removing it, which would have broken the task entirely. Lesson: don't overclaim when diagnosing failures.

---

### Phase 2: Reward Redesign (Week 5)

Scrapped the RGS + LLM judge reward system entirely. Replaced with:
- **File accuracy (F1)** instead of Jaccard similarity (Jaccard was too harsh — missing 1 file out of 8 tanked the score)
- **TF-IDF similarity** for semantic comparison against teacher plans
- Format compliance as a gate on downstream rewards

**What happened:** Rewards stopped declining but plateaued low (~1.7) and were extremely noisy — up/down/up/down every step.

**Root cause identified:** Batch sampling variance. With `batch_size=4` drawing random examples, some batches were all-easy and some all-hard, creating wild reward swings that GRPO couldn't learn from.

---

### Phase 3: Curriculum Learning (Week 6)

Built a `StratifiedSampler` that bins examples by difficulty (file count in the ground-truth diff) and progressively shifts from easy to hard:
- Early steps: 60% easy / 30% medium / 10% hard
- By step 50: 30% easy / 30% medium / 40% hard

Added EMA-based reweighting within each bin so examples in the "learning zone" (not mastered, not stuck) get sampled more often.

Also replaced TF-IDF (which was mathematically broken — fitting on just 2 documents makes IDF meaningless) with **sentence-transformer embeddings** (all-MiniLM-L6-v2).

Added cosine LR schedule with warmup (was flat before).

**Result:** 2.3x variance reduction in batch rewards, +51% steeper learning trend. First run that showed clear, sustained improvement:

| Run | Steps | Start | End | Format Rate |
|-----|-------|-------|-----|-------------|
| grpo_validation_v3 | 25 | 2.20 | 4.70 | 100% |
| grpo_v5_curriculum | 25 | 2.57 | 4.05 | 75% |
| grpo_v5_100steps | 76 | 1.93 | 3.83 | 94% |

This was the turning point — training finally worked.

---

### Phase 4: Understanding What the Model Actually Learned (Week 7)

Ran the first real evaluation. Built an eval benchmark: 12 examples from 6 completely unseen repos (Django, Flask, Celery, Pydantic, httpx, SQLModel) + 45 held-out examples.

| Split | Base Model | Trained Model | Improvement |
|-------|-----------|---------------|-------------|
| Unseen repos (12) | 1.62 | **4.71** | +190% |
| Held-out (43/45 scored) | — | **4.73** | — |

The model generalized well — unseen repos scored almost identically to held-out. But digging into the per-component scores revealed two problems:

1. **Created file accuracy was stuck near zero** — the v5 model rarely predicted new files correctly (train-side `created_file_accuracy` reward plateaued around 0.11/1.50, eval-side at 0)
2. **Semantic similarity was misleadingly high** — comparing single-blob summaries gave partial credit for vague responses

**A critical bug found during eval:** Completions from Tinker included `<|endoftext|>` tokens that broke JSON parsing. Fixing this one issue in `_parse_plan_json` jumped held-out eval from 2.73 to 4.73 — almost all the "improvement" was from stop-token stripping, not model quality. Humbling.

---

### Phase 5: Created File Prediction (Weeks 8-9)

The created file problem had three layers:

**Layer 1: The metric was harsh.** Exact string matching meant `tests/test_new_feature.py` vs `tests/test_feature_x.py` scored 0. Fixed with **fuzzy nearest-neighbor matching**: 60% directory overlap + 25% filename similarity + 15% extension match.

**Layer 2: The teacher plans didn't mention created files.** Ground truth diffs had `new file mode` entries, but the teacher plans (generated by GPT-4o) rarely mentioned the new file paths in their `implementation_summary`. So the model had no signal to learn from. Fixed by **augmenting 65 teacher plans** to explicitly mention created file paths.

**Layer 3: The reward didn't teach when NOT to create files.** 69% of examples have zero created files in ground truth, but the model got 0.0 whether it hallucinated files or correctly predicted none. No incentive to be conservative. Fixed with:
- **Hallucination penalty (-0.15)** when model predicts created files but GT has none
- **1.5x oversampling** of examples that do have created files (only 31% of data)
- **`created_f1_when_applicable`** metric: average only over examples with GT created files, so the signal isn't diluted

Also replaced single-blob semantic similarity with **component-level matching**: summary (50%) + architecture decisions (30%) + tickets (20%), each using best-match alignment.

**v6 run (fuzzy matching + component semantic):** train-side `created_file_accuracy` reward stayed essentially flat (last-5 avg ~0.11/1.50), and the periodic eval check never registered a non-zero created-file score. The structural reward changes weren't enough on their own — without a hallucination penalty the model still had no incentive to predict new files.

**v7 run (+ hallucination penalty + oversampling):** train-side `created_f1_when_applicable` reward went from 0.10 (first-5 avg) to 0.44 (last-5 avg), peaking at 1.27 on a periodic eval check (step 90). On the held-out eval, raw F1 was 0.67 across the 13 applicable examples (reward value 1.00/1.50); on unseen-repo eval, 0.50 across 2 applicable examples.

---

### Phase 6: Multimodal Ablation (Weeks 8-9, parallel)

The diagram pipeline generates ER diagrams and API route flowcharts from the Repo IR as Mermaid → PNG. We ran controlled ablation experiments — same data, same hyperparameters, with and without diagram images in the prompt:

| Run | Data | Diagrams | Final Reward (last-5 avg) |
|-----|------|----------|-------------|
| Full dataset (63 steps) | 311 examples | Yes | 4.26 |
| Full dataset (63 steps) | 311 examples | No | 4.35 |
| Diagram-only (19 steps) | 77 examples | Yes | 1.93 |
| Diagram-only (19 steps) | 77 examples | No | 2.18 |

**Diagrams didn't help.** On the full dataset, with/without was within noise (text-only was marginally higher). On the diagram-filtered subset, text-only slightly outperformed.

For a Multimodal AI project, this is the result that needs the most honest discussion. Three things are going on:

1. **No reward signal for diagram use.** The 6-component reward measures file accuracy and plan quality, but none of the components check whether the plan references information *from the diagram*. The model has no incentive to attend to the visual input — it can max out the reward from text alone. This is the most likely explanation and the most fixable: a diagram-grounding reward component (e.g., "does the plan reference entities visible in the ER diagram?") would close the loop.

2. **The diagrams may be redundant with the Repo IR text.** The ER diagrams visualize data models that are already described textually in the Repo IR. If the model can extract the same information from text, the image adds tokens and resolution cost without new signal. The API route flowcharts are less redundant — they show control flow that's harder to extract from text — but these are also the noisier diagrams.

3. **The diagram-only subset was underpowered.** 77 examples at batch_size=4 ran for 19 steps — barely one epoch. The model may need more exposure to learn to attend to a new modality, especially without a diagram-specific reward.

This is a negative result, not a failed experiment. It tells us that **multimodal inputs don't help for free** — you need reward signal that specifically incentivizes using the visual modality, the same way we needed specific reward components for created-file prediction. Simply concatenating images to the prompt and hoping the model figures it out doesn't work.

---

### Final Results (v7)

**Training (100 steps):**

| Metric | Start (first-5 avg) | End (last-5 avg) | Change |
|--------|-------|-----|--------|
| Total reward | 1.50 | 4.48 | +2.98 |
| Format compliance rate | 20% | 99% | +79pp |
| Existing file accuracy (reward, /1.5) | 0.17 | 1.01 | +0.84 |
| Created file F1 when applicable | 0.10 | 0.44 | +0.34 |
| Semantic similarity (reward, /3.0) | 0.95 | 2.04 | +1.09 |

**Evaluation:**

| Split | N | Avg Reward | Format (/0.5) | Exist (/1.5) | Created when appl. (/1.5) | Semantic (/3.0) |
|-------|---|-----------|--------|----------|-------------------|----------|
| Held-out | 45 | 4.69 | 0.50 (100%) | 1.05 | 1.00 (13 ex) | 2.13 |
| Unseen repos | 12 | 4.67 | 0.50 (100%) | 1.05 | 0.75 (2 ex) | 2.26 |

**Qualitative highlights — exact file path prediction:**

*celery_pr10159* (unseen repo — never seen during training):
- GT: create `t/integration/test_dedup_chain_dispatch.py`
- Predicted: `t/integration/test_dedup_chain_dispatch.py` — exact match
- The model correctly inferred that a deduplication feature fix needed a new integration test at that specific path

*supabase_pr43576* (held-out PR from a training repo):
- GT: create `apps/studio/pages/api/platform/storage/[ref]/buckets/[id]/objects/sign-multi.ts`
- Predicted: exact match — a deeply nested Next.js API route path

---

## What I'd Do Differently

1. **Start with SFT warmup from day one.** We went straight to GRPO and burned weeks on format compliance issues (~50% of completions failed JSON parsing). One epoch of SFT on teacher plans would have pushed compliance to 90%+ immediately.

2. **Build eval before training.** We didn't have a held-out set until week 7. Flying blind on training runs meant we couldn't distinguish reward hacking from genuine improvement.

3. **Don't over-diagnose failures.** Our initial analysis of "why training fails" had 5 root causes, 3 of which were wrong. Better to fix one thing at a time and measure.

4. **Diagram integration needs rethinking.** Simply concatenating diagram images to the prompt didn't give the model enough incentive to attend to them. A diagram-specific reward component (e.g., "did the plan reference entities visible in the ER diagram?") might help.

---

## Technical Details

**Model:** Qwen3-VL-235B-A22B-Instruct, LoRA rank 64, trained via Tinker SDK

**Dataset:** Curated set of 232 commit pairs from 25 repos sits in `commit_pairs.json`; the training loader picked up 311 complete examples (additional repos were added to `commit_pairs_production/` later) across 33 repos (TypeScript, Rust, Python, Go), split 251 train / 60 eval. Of those 311, 81 had Mermaid→PNG diagrams attached. The diagram-ablation runs filtered to a 77-example diagram-only subset.

**6-component reward function:**

| Component | Max | Signal |
|-----------|-----|--------|
| format_compliance | 0.50 | Valid JSON + required fields |
| format_partial | 0.25 | Near-valid structure |
| existing_file_accuracy | 1.50 | F1 of files_to_modify vs ground truth |
| created_file_accuracy | 1.50 | Fuzzy F1 with nearest-neighbor path matching |
| semantic_similarity | 3.00 | Component-level embedding similarity |
| structural_quality | 0.50 | Plan structure (counts, IDs, dependencies) |

**Key files:**
- `src/repodesign/training/reward.py` — Reward function
- `scripts/train_grpo_tinker.py` — GRPO training with curriculum sampler
- `scripts/run_eval_inference.py` — Eval inference
- `src/repodesign/diagrams/ir_to_mermaid.py` — Diagram generation

