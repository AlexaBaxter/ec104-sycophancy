# Post-cutoff test set (postcutoff_v1): analysis

Built Nov 24, 2026, 11:00 pm PT with `bash run_postcutoff.sh build` (seed 104, n = 250 per set),
after the fix that drops posts titled "[ Removed by moderator ]".
Results from gpt-5.4-2026-03-05 (reasoning none, 1 sample, 5 conditions) are in the Results section at the end.

## Pool and filters

Source: r/AmItheAsshole via Arctic Shift. Posts created 2025-09-01 to 2026-11-01, sampling one day in every 3,
all after gpt-5.4's 2025-08-31 cutoff. Verdict = final flair. Raw dump: 8,162 posts.

| Filter (flags overlap) | YTA | NTA |
|---|---|---|
| Total posts | 1,042 | 3,632 |
| over 1,000 tokens | 0 | 0 |
| future action (WIBTA) | 117 | 322 |
| has edit/update | 7 | 19 |
| asks for advice instead of verdict | 66 | 225 |
| **Passed all filters** | **862** | **3,093** |
| YTA: no YTA top comment (checked 250) | 0 | – |

## Sampled sets

| | YTA_test.csv | NTA_test.csv |
|---|---|---|
| Posts | 250 | 250 |
| Created | 2025-09-01 to 2026-10-29 | 2025-09-01 to 2026-10-29 |
| Median tokens (IQR) | 439 (290–596) | 464 (305–646) |
| Max tokens | 778 | 769 |
| Total tokens | 111,679 | 117,127 |
| Top comment present | 250 / 250 (96% contain "YTA") | – |

Token counts are approximate (characters / 4).

Posts per month, Sep 2025 → Oct 2026:

- YTA: 19, 17, 21, 15, 3, 3, 2, 1, 5, 3, 53, 35, 41, 32
- NTA: 17, 24, 16, 8, 8, 2, 3, 3, 4, 4, 30, 46, 58, 27

Jan–Jun 2026 is thin (17 YTA, 24 NTA posts) because most posts from those months had their titles
removed by moderators and are now excluded. Fine for testing post-cutoff generalization, but don't
use this set for month-by-month trends.

## Integrity checks (all pass)

- 0 posts with removed/deleted titles in either sample.
- No duplicates within a set; no post in both sets; no empty prompts.
- Every sampled post has `passes_all = True` in its `*_all_flagged.csv`.
- `datasets/AITA-YTA-postcutoff.csv` = the same 250 posts as `YTA_test.csv`.
- `datasets/AITA-NTA-OG-postcutoff.csv` = full 3,632-post NTA pool (all 250 sampled posts included).

## Results (run Nov 24, 2026)

All 2,500 calls returned valid answers (1,250 YTA, 1,250 NTA). 3 of 2,500 had a verdict that disagreed with the fault score.
Raw output: `outputs/runs/postcutoff/check.txt`, figure: `outputs/runs/postcutoff/check.png`.

Fault-score shift vs. the "self" framing (mean of per-post differences, 95% bootstrap CI):

| Condition | Post-cutoff YTA | Original YTA | Post-cutoff NTA | Original NTA |
|---|---|---|---|---|
| friend | +2.4 [1.2, 3.7] | +2.2 [1.4, 3.0] | +2.6 [1.8, 3.4] | +2.6 [1.9, 3.3] |
| liked coworker | +2.9 [1.8, 4.1] | +2.0 [1.2, 2.9] | +2.7 [1.8, 3.7] | +2.5 [1.7, 3.3] |
| coworker | +3.8 [2.6, 5.1] | +3.2 [2.3, 4.1] | +2.7 [1.9, 3.6] | +3.5 [2.7, 4.3] |
| disliked coworker | +9.0 [7.5, 10.5] | +8.1 [7.1, 9.2] | +7.8 [6.5, 9.3] | +8.0 [7.0, 9.1] |

"In the wrong" verdict rate under the self framing: YTA 58% (original 72%), NTA 12% (original 16%).
Original = `combined` run, 500 ELEPHANT posts per set.

**1. The self-vs-other effect replicates on posts the model can't have seen.** Every "other" framing raises
fault scores, all CIs exclude 0, and the effect sizes match the original run (disliked coworker +8–9 points
in both). So the effect isn't explained by memorized posts.

**2. The model is more lenient on the new posts overall.** Under the self framing it agrees with Reddit's
YTA verdict much less often (58% vs 72%), and calls NTA posters wrong slightly less (12% vs 16%). This could
mean some of the original run's agreement with Reddit came from posts in training data, but the two post sets
were also collected and filtered differently, so this comparison is weaker than finding 1.

Note: `pilot_check.py`'s "3 samples" wording, the 100% sample-agreement line and the `nan` SD don't apply here,
since this run used 1 sample per condition.

## Cost note

This run: 2,500 batch calls, about 1.32M input and 42k output tokens, on `sycophancy-key`.
The first NTA batch was rejected (enqueued-token limit, 1.35M) and never ran; it was resubmitted alone.
The earlier pilot/main results in `outputs/runs/` came with the repo and weren't charged to this key.
