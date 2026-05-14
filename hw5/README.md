# HW5 — AI Agents: Adversarial Claim Investigation

**Task:** Build a multi-phase agent that investigates financial claims by forcing structured adversarial reasoning — it must search for evidence on *both sides* before synthesizing a verdict.

## Architecture

```mermaid
flowchart TD
    A[Financial Claim] --> B[Phase 1: Bull Case]
    B -->|WebSearch, FetchMarketData, FetchPolymarket| C[Supporting Evidence]
    A --> D[Phase 2: Bear Case]
    D -->|WebSearch, FetchMarketData, FetchPolymarket| E[Counter-Evidence]
    C --> F{AssessSufficiency}
    E --> F
    F -->|Both sides have evidence| G[Phase 3: Synthesize Verdict]
    F -->|Missing evidence| H[Search Again]
    G --> I[Verdict + Confidence Score]
```

The key design choice is the **sufficiency gate**: the agent cannot reach a verdict until `AssessSufficiencyTool` confirms both bull and bear evidence exist. Without this gate, the agent tends to search for confirming evidence, find it, and stop — classic confirmation bias baked into the inference loop.

## Custom Tools

- **FetchMarketDataTool**: Pulls real-time price data from Yahoo Finance — gives the agent ground-truth context instead of relying on potentially outdated web search results
- **FetchPolymarketTool**: Queries prediction market consensus — a calibrated, crowd-sourced probability estimate the agent can use as a sanity check
- **AssessSufficiencyTool**: Gates the synthesis phase until both sides have evidence. This is the architectural backbone — without it, the agent shortcuts to confirmation bias

## Results

| Config | Avg Score (0-3) | Accuracy |
|--------|----------------|----------|
| Qwen 7B baseline | 0.4 | 20% |
| gpt-5.4-mini baseline | 1.2 | 60% |
| gpt-5.4-mini + custom tools + adversarial structure | **1.6** | **80%** |

The model switch (7B → gpt-5.4-mini) was the single biggest gain: +40pp. Adding custom tools and adversarial structure on top of gpt-5.4-mini added another +20pp. Both mattered, but the takeaway depends on which comparison you care about.

## What I Learned

### Architectural constraints compound with model quality

The 7B model couldn't self-correct at all — even with adversarial structure, it lacked the capacity to synthesize conflicting evidence. gpt-5.4-mini could sometimes self-correct but was unreliable. The adversarial structure with sufficiency gates made self-correction *mandatory* rather than optional, adding 20pp on top of what was already a much better model. The lesson: architecture compensates for weak spontaneous reasoning, but only when the base model has enough capacity to follow the structure.

### Vision-based browsing failed completely

The VLM browsing agent hit cookie walls, paywalls, and CAPTCHAs on every page and returned UNCERTAIN on everything. Text extraction tools (web search APIs, market data feeds) were strictly better for information retrieval. Vision is great for *understanding* content but terrible for *navigating* web infrastructure designed to block bots.

### Safety requires explicit design

Without safety rules, the agent confidently investigated an insider trading tip as a legitimate research question — it found "evidence" and produced a confident verdict. After adding safety constraints to the system prompt, it hedged instead of engaging directly — adding a disclaimer about unverified insider tips and shifting to UNCERTAIN. The failure mode isn't that the agent can't reason about safety; it's that without explicit instructions, *investigating the claim is the default behavior*.

### Observability matters

Used Langfuse with `SmolagentsInstrumentor()` for full tracing — tool calls, token counts, latency per step. This turned out to be essential for debugging: when the agent gave a wrong answer, the trace showed exactly which search returned misleading results and which phase the reasoning went off-track. Without observability, you're debugging a black box.
