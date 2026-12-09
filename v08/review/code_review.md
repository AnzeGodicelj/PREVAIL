# Code review: v05 step notebooks (commit 105361c)

Reviewed on 9 December 2026: all 16 steps, 4,509 lines. Lens: correctness, readability for a beginner, duplication,
tests. Security and performance: nothing to report (no secrets, no network calls, no user input; the slowest step
runs in about 15 seconds).

## Summary

The arithmetic is sound: every quoted number has a check, the steps reproduce from an empty ledger, and the forecast
reproduces v03's run of case A exactly. The problems were about reading the code, not about its results.

## Findings

| # | Step | Finding | Kind | v06 |
|---|---|---|---|---|
| 1 | 02 | The four-person edit broke a tie with `4.0001` to make the sort come out right. Fragile and confusing. | Correctness risk | Fixed: the by-hand function uses "last month ≥ event month" for the risk set; the fast function sorts events before censorings at equal times. |
| 2 | 02, 10 | The log-rank arithmetic was written out four times as dense one-liners (`np.cumsum(a[::-1])[::-1]`). | Readability, duplication | Fixed in step 02: one by-hand function, one fast function, each line explained; the fast one is checked against the by-hand one and against SciPy's `logrank`. Step 10 keeps its own copy (no shared helpers, by decision). |
| 3 | 02 | No check against a trusted implementation. | Test gap | Fixed: SciPy's log-rank test gives the same Z to 6 decimals. |
| 4 | 06, 11 | Nested list comprehensions built the half-year hazard ratios. | Readability | Fixed: plain loops, one operation per line. Results identical. |
| 5 | 10, 12 | `lambda` functions inside `brentq` with no explanation. | Readability | Fixed: named inner functions with a comment on what "zero" means; `lambda` explained where it remains (step 12). |
| 6 | 11 | Eight random streams are drawn and seven are not used. | Readability | Kept (they keep each world's noise identical to v01-v03) and explained in the text and in the comments. |
| 7 | 01 | A label position was defined and then overwritten on the next line. | Dead code | Fixed. |
| 8 | 04 | A check of the form `a == b or abs(a - b) < tol`. | Redundant | Fixed. |
| 9 | all | The setup lines and the six colours are repeated in every step and can drift apart. | Duplication (by design) | Mitigated: `tools/check_steps.py` fails if the colour or style line differs between steps, if a step's number or `CHECK` is wrong, if a code line has no comment, if figure numbers are out of order, or if the excluded name appears. |
| 10 | all | A failed check showed a bare `AssertionError`. | Usability | Partly fixed: step 00 explains what it means and what to do; new checks carry a message. Older checks still show the values only. |
| 11 | - | No test of the false-win chance when the drug does nothing. | Test gap | Fixed in step 16, Section 7: 0.2% false stops, 2.4% false wins. |
| 12 | 00, 15 | The headline numbers appear in several places. | Consistency | Fixed: step 00 types them once, writes them to the ledger, and step 15 checks them against the computed forecast. |

## What looks good

- One ledger with a unit, a status and a source for every number; steps exchange numbers only through it.
- Each step runs alone from a clean kernel; a second full run leaves the ledger unchanged.
- Fixed seeds; the same draw order across versions, so forecasts differ only in their inputs.

## Verdict

Approve with the changes above. Remaining for a later version: messages on the older checks (finding 10).
