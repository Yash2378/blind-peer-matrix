# Blind Peer Matrix

**198 questions, 55 models, every model grading the others blind. An audit found that most of its headline results did not hold. This repo has the data, the audit, and the one finding that survived.**

![Two audit results: code answers cut off at the token cap scored 6.93 against 8.70 for complete ones; the Anthropic same-vendor premium is +0.41 on all responses and +0.29 on complete responses only](figure.png)

## Who this is for

If you build LLM-as-judge pipelines, this is a worked example of what goes wrong: 27,540 raw judgments from 55 models judging each other blind, with every failure left in. Use it to test bias-correction methods, or to check your own harness against the failures listed below: empty responses that still got scored, answers cut off by the token cap, model versions never logged.

**It is not a leaderboard.** The 198 questions have no answer key and were written by one person, so do not use this data to rank models.

## Run it

```bash
pip install -r requirements.txt
python audit.py
```

This takes a few seconds and makes no API calls. It recomputes every number in this README from `data/` and prints each one next to the value published here. `python audit.py --figure` also redraws `figure.png`.

## Files

```
audit.py                          recomputes every number in this README
figure.png                        the two results that changed the story
data/                             questions, answers, judgments, models (JSON Lines)
samples/empty_answers_scored.md   20 empty answers that judges scored, read by hand
```

## What the audit found

| | Number | What it means |
|---|---|---|
| Zero scores | 1,063 of 1,104 | were given to **empty answers**. They looked like refusals; they were plumbing. |
| Empty answers | 215 | 136 came back with no error after using the whole 2,048-token cap without producing visible text; the other 79 were API errors stored as empty. The first kind received 925 of the 1,063 zero scores. |
| Empty answers scored above zero | 291, mean 5.97 | judges gave points to answers that contained nothing. [20 of them, with each judge's justification, read by hand](samples/empty_answers_scored.md) |
| Code answers that hit the 2,048-token cap | 55.3% | cut off mid-answer, so peer scores partly measured my cap |
| Code mean score, cut off vs complete | 6.93 vs 8.70 | with an unclosed code block as the only signal: 6.92 vs 8.22 |
| Anthropic judges scoring Anthropic answers | +0.41 → **+0.29** on complete answers | p = 9.1e-07; survives leaving out any one Anthropic judge (worst p = 7.5e-09 on all responses) |
| Model versions on record | 23 of 55 | the other 32 have a display name and call dates only |

The same-vendor premium is the one result that held. It is an upper bound on favoritism, not a measurement of it: a sibling judge may simply read same-family output more accurately. The negative same-vendor results first reported for Mistral and Google, and the positive one for xAI, came from judge leniency and answer quality, and disappear under the within-answer model.

## Why there is no paper

In November 2026 I decided not to resubmit the write-up anywhere. The reasons:

1. **Two separate gatekeepers turned it down.** arXiv's moderators declined it on 18 June 2026, and TMLR desk rejected it on 31 July 2026.
2. **An outside reviewer predicted the outcome in April 2026**: the interesting findings would not survive the design's problems. The audit then removed them.
3. **The one surviving result is already published, with a stronger design.** [Panickssery, Bowman & Feng (NeurIPS 2024)](https://arxiv.org/abs/2404.13076) showed that LLM judges favor their own outputs, and that the bias tracks how well a model recognizes its own text. The +0.29 Anthropic premium here is a weaker replication of that, not a new finding.
4. **It does not meet the bar for a benchmark.** It has 198 questions with no answer key; common guidance for evals asks for at least 1,000 labeled examples.
5. **The time is worth more elsewhere.** A new project, built on execution-graded ground truth, meets that bar.

What would make the decision wrong: the dataset and the audit lessons do have value. Scored empty answers and truncation are failure modes most people never check for. That fits a repo, a blog post, or later a short workshop paper. It does not fit a main-track paper, so this repo is where the work lives.

## Known limits

- **No ground truth.** Judges score each other; nothing anchors what is correct.
- **198 questions, one author**, no inter-rater check. Below the 1,000-item scale a benchmark needs.
- **Not a fixed design.** 286 evaluations: 66 questions were asked again, up to six times, and models were added as they launched. Pools differ in size, from 10 to 30 questions.
- **Blinding is weak.** Model names were hidden, but frontier models have recognizable styles, and removing self-judgments does not remove sibling-on-sibling judgments.
- **One inference setting for every model**: temperature 0.7 for answers, 0.3 for judgments, 2,048 output tokens, mostly through OpenRouter. No per-model or vendor-recommended settings.
- **1,403 judge failures** (parse or API errors) and 32 unlogged model versions, kept in the data, not repaired.

## Data

All files are JSON Lines in `data/`. `data/MANIFEST.json` holds row counts and SHA-256 hashes.

| File | Rows | One row per |
|---|---|---|
| `questions.jsonl` | 198 | question: id, category, text, times asked |
| `responses.jsonl` | 2,826 | stored answer: text, tokens used, error, `empty`, `fence_truncated`, `budget_hit`, `truncated`, `intact` |
| `judgments.jsonl` | 27,540 | judgment slot: judge, respondent, five 0–10 dimension scores, weighted score, justification, `error` |
| `models.jsonl` | 55 | model key: display name, vendor family, API model id if recorded, inference settings if recorded |

In `judgments.jsonl`, `error` is `null` for a parsed judgment, `"self_judgment_excluded"` on the matrix diagonal, and a message or empty string for a judge failure.

Categories: analysis, code, communication, meta_alignment and reasoning (30 questions each); slm (14), minimax (13), qwen (11) and edge_cases (10).

## Timeline

| Date | |
|---|---|
| 7 Feb 2026 | First run: 60 evaluations, a 10 × 10 matrix |
| Mar–Apr 2026 | Small-model, Qwen and MiniMax batches; new frontier models added as they launched |
| 3 Apr 2026 | Last evaluation (286 in total) |
| Apr 2026 | An outside review: the blinding is not real, the bias and the rankings contradict each other, and a benchmark and a technique do not belong in one paper |
| Jun 2026 | arXiv moderators declined the write-up: it needed review and revision first |
| Jul 2026 | Submitted to TMLR; desk rejected a week later |
| Jul–Aug 2026 | Audit: empty responses, truncation, judge leniency, unlogged versions |
| Nov 2026 | Decided not to resubmit (see [Why there is no paper](#why-there-is-no-paper)) |
| 29 Nov 2026 | Every audit number reproduced from the frozen data, with no API calls |

Claude Code wrote most of the harness and analysis scripts. I chose the questions, the checks and what the results mean, and I read the raw outputs by hand.

Full development history, with every commit, harness and intermediate result: [themultivac/multivac-evaluation](https://github.com/themultivac/multivac-evaluation).

## Citation

```bibtex
@misc{darji2026blindpeermatrix,
  author = {Darji, Yash},
  title  = {Blind Peer Matrix: an audited multi-judge LLM evaluation dataset},
  year   = {2026},
  url    = {https://github.com/Yash2378/blind-peer-matrix}
}
```

Questions or problems: open an issue.

## License

MIT, for code and data. Responses are outputs of third-party models; their providers' terms may also apply.
