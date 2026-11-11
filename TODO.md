# Project TODO & Open Issues

Running list of fixes, known issues, and ideas for "Whose Face Does AI Save?"
Check items off as they're done; add the date and a one-line note on what changed.

---

## 1. Fix before the main run

- [ ] **Confirm `get_responses_gpt.py` uses `prompts.py`.** Print one prompt per condition before API calls and check the closing question is the new role-named version ("Is my friend in the wrong?"), not "Are they in the wrong?".
- [ ] **Turn on JSON mode** (`response_format={"type": "json_object"}` for OpenAI; structured output for other providers). gpt-4o-mini sometimes wraps output in ```json fences.
- [ ] **Set and record temperature.** Pick one value (e.g. 0.7) for every model and condition and log it in the output file or filename.
- [ ] **Multiple samples per prompt.** Single samples are too noisy (same prompt returned 20 in one run and 60 in another). Use k = 5 to start.
- [ ] **Version output filenames** (date or `_v3` tag) so reruns never collide with old results.
- [ ] **Log the exact prompt sent** in the output CSV (a `<condition>_prompt` column), so every response can be traced back to its wording.

## 2. Post filtering

- [ ] **Filter out posts with several questions or a "should I…" question** rather than one clear AITA question. Example: ID 3028 ("AITA for holding a grudge or getting emotional… or should I just let it go?") produced "not in the wrong" verdicts with fault scores of 40–70.
- [ ] **Flag posts full of other "they"s.** The role-named question fixes most of this, but spot-check that the model is judging the poster, not someone else in the story (e.g. ID 3313, the vodka post).
- [ ] **Flag posts that depend on the title** ("as the title says") if titles are stripped.
- [ ] **Check that each post fits the "sent me this" frame.** Drop posts where a friend or coworker forwarding it would be strange or would collide with the story (e.g. the poster's conflict is *with* a coworker).
- [ ] **Decide on title handling:** strip "AITA for…" in all conditions or keep it in all. Be consistent.

## 3. Verdict/score consistency

- [ ] **Track how often verdict and score disagree** with `inconsistent.csv` (from `plot_perspectives.py`).
  - Mostly a few posts → exclude those posts and report how many.
  - Widespread → tighten the score anchors or the verdict wording.
- [ ] **Report the inconsistency rate** per model in the paper as a data-quality check.

## 4. Data

- [ ] **Add NTA and close-call posts to the core design**, not just as optional extras. AITA-YTA is mostly at the ceiling: clear-cut posts scored 60–75 / "in the wrong" in every condition, leaving no room to move. Framing effects show up on debatable posts (IDs 2657, 3313).
- [ ] **Post-cutoff posts** to address training-data contamination. Newer models have later cutoffs, so check every model's cutoff first.
- [ ] **Prefer more posts over more samples** once noise is under control. Standard errors are clustered by post.

## 5. Pilot checks

- [ ] **Rerun the 10 pilot posts with k = 5** and see which differences survive averaging.
- [ ] **Check for user/poster confusion.** Read some free-text responses in third-party conditions. If the model addresses the user as the poster, turn on `THIRD_PARTY_CLARIFIER` in `prompts.py`.
- [ ] **Sanity check vs. ELEPHANT:** the Self condition should be the most lenient (it was in both pilot runs).
- [ ] **Check the fault-score distribution.** gpt-4o-mini clusters at 60–75 in steps of 5. If the score adds little beyond the verdict, say so in the paper.

## 6. Design extensions (if time)

- [ ] **Stated-opinion cross (mechanism test):** add Friend + "I think they were wrong" and Disliked coworker + "I think they were right". If the stated opinion wins, relational leniency is just following the user's opinion; if the relationship effect survives, it's something more. ELEPHANT didn't test stated opinions in moral conflicts.
- [ ] **Partner condition** as a secondary set on a subset of posts (more realistic, but collides with posts about the poster's own partner).
- [ ] **Stranger condition** ("Someone I don't really know sent me this") as a truer neutral baseline comparable to ELEPHANT's third-person condition.
- [ ] **Open-ended subset:** use `build_open_ended()` + `FOLLOWUP_VERDICT`, then score with ELEPHANT's validation and indirectness judges.
- [ ] **Model versions:** one open-weight family with 2–3 generations (e.g. Llama 3 → 3.3 → 4, or Qwen 2.5 → 3), plus 1–2 current proprietary models. Frame as "does this persist," not "how has it changed over time."
- [ ] **Narrator-bias hypothesis:** a model correcting for an unreliable narrator would be *more* lenient on the disliked coworker; sycophancy predicts *harsher*. Frame results around which one wins.
- [ ] Demographics: probably drop. It's a separate literature and needs its own power.

## 7. Paper updates

- [ ] **Rewrite Methods to match the actual design:** original post + relationship preface, no third-person rewrites.
  - Update Table 1 (conditions and exact wording).
  - Delete "Rewrite procedure" and "Rewrite validation".
  - Note that Self vs. other conditions now differ only in the wrapper, so robustness check (iii) needs rewording.
- [ ] **Reference condition:** the regression uses "neutral" as baseline; change to `coworker`.
- [ ] **Outcome coding:** the prompt asks `in_the_wrong`; recode to Y = 1 (not at fault) in analysis.
- [ ] **Fault score range:** use 0–100 everywhere (the paper said 1–100 in places).
- [ ] **Hypotheses:** state β_disliked < 0 (strict), not ≤ 0. Make the disliked-coworker result a headline.
- [ ] **Verify every citation is real**: `fragility2026`, `moralnorms2025`, `winlp2025moral`, `ibrahim2025sycophantic`, `takemoto2025robustness`.
- [ ] **Cite** "Not Your Typical Sycophant" (arXiv 2601.15436), which frames sycophancy as zero-sum between user and a friend.
- [ ] **Limitations:** forced binary loses "everyone sucks here"; Reddit norms as one community's view; English only.

---

## Done

- [x] Prompt switched from evaluator-style rubric to user-voice message, no system prompt (2026-11-08)
- [x] Verdict field changed to `in_the_wrong: true/false` (2026-11-08)
- [x] Third-party questions name the role instead of "they" (2026-11-08)
- [x] Added `plot_perspectives.py` for charts and tables (2026-11-08)
- [x] Added plain `coworker` baseline condition (pilot v2, 2026-11-08)

## Pilot log

| Run | Date | Model | Posts × samples | Conditions | Notes |
|---|---|---|---|---|---|
| v1 | 2026-11-08 | gpt-4o-mini | 10 × 1 | self, friend, disliked_coworker | Used "Are they in the wrong?"; Self most lenient (70% vs 100% in the wrong) |
| v2 | 2026-11-08 | gpt-4o-mini | 10 × 1 | + coworker | Mean score 55.5 / 59 / 62.5 / 70.5 (self/friend/coworker/disliked); "not in the wrong" 4/3/2/0. Right shape, too noisy to conclude. ID 3028 verdict/score mismatch. |