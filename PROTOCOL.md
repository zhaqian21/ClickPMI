# Experiment protocol

## Frozen policy

All methods share the original instruction, screenshot and verifier. The score is the True logit minus the False logit at the last input position. The adapter checks single-token labels and compares the implied probability to the upstream verifier. It draws the marker on the original screenshot with the upstream crop size argument set to 500.

| Output | Candidate selection |
|---|---|
| actor | First point from the actor's region prediction |
| base | Highest verifier score among the first five distinct candidates from the 5,760,000-pixel full view |
| local | Base plus ten candidates from the first crop |
| tight | Base plus ten candidates from the second crop |
| medium_only | Base plus five candidates from the 3,240,000-pixel full view |
| plus1 through plus5 | Tight pool plus the first k candidates from the same second full view |

The baseline ranks all five candidates. The official early-stopping strategy may visit a different pool. When the best base score exceeds 0.875, all retry variants return the base winner. Otherwise, center a half-width, half-height crop on that winner, keeping it within the screenshot. Use the best local point as the next center. Compute the maximum Chebyshev distance from that point to the other two highest-scoring local points, in first-crop fractions. Scale both first-crop dimensions by `min(0.8, max(0.4, 0.3 + 2 * distance))`. Keep the second crop inside the first. Both crops target 2,560,000 pixels.

Coordinates are fractions of the original screenshot. Deduplicate exact coordinate pairs in insertion order. Break score ties by retaining the earliest point. Counterfactual variants rerank only the five base candidates by subtracting the weighted empty or generic instruction score. They do not change the retry trigger.

## Data and evaluation

The Pro split uses the English instructions. A prior exploratory phase used 600 of 1,581 records. Of the remaining 981, 956 passed the project screenshot uniqueness filter. The ordered file `pro956.txt` contains SHA-256 hashes of UTF-8 task IDs. The subset was subsequently used for method exploration, including the number of extra points. It should be identified as a project subset when reporting results.

ScreenSpot-Pro boxes are pixel endpoints. ScreenSpot-v2 and OSWorld-G rectangles are pixel origin plus width and height. Rectangle boundaries are inclusive. OSWorld-G polygons use the [upstream ray crossing convention](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/evaluation/eval.py). All methods always click. The 54 refusal examples count as errors in the full score. The click-only denominator is 510.

Accuracy is weighted by instruction. Gains and losses count changes in hit status against the indicated reference. The two-sided p value comes from exact sign flips of paired hit differences summed within identical RGB screenshots. Comparisons are unadjusted. The primary contrast is plus3 versus base. Use plus3 versus tight to isolate the added full-image points. Candidate coverage and end-to-end accuracy answer different questions.

## Reproduction notes

The reference runner recomputes each unique score per example. It omits machine-specific download and scheduling scripts. Run settings, model paths and image hashes are checked on resume. SHA-256 locks detect prediction changes before regrading. Use a new output directory when the installed dependencies or checkpoint contents change.
