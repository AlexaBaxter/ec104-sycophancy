# Test set filter report

- Sample size per dataset: 500
- Random seed: 104
- Token counting: approximate (characters / 4)

Flags overlap, so a post can be flagged by more than one filter.

| Filter | YTA | NTA |
|---|---|---|
| Total posts | 2000 | 1591 |
| over 1000 tokens | 38 | 24 |
| asks about a future action (WIBTA / would I be) | 357 | 258 |
| has an edit/update (written after Reddit responded) | 494 | 291 |
| ending asks 'should I…' or for advice instead of a verdict | 81 | 72 |
| **Passed all filters** | **1204** | **1031** |

## Sampled

- **YTA_test.csv**: 500 posts, median 373 tokens, total 204,439 tokens
- **NTA_test.csv**: 500 posts, median 460 tokens, total 236,673 tokens
