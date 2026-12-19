# Phase 2: exact-point and paired-instruction diagnostics

Main reports accuracy in percent. Four GUI-Actor variants q2, q7, t3 and t7 correspond to Qwen2 2B, Qwen2 7B, Qwen2.5 3B and Qwen2.5 7B. The verifier is GUI-Actor-Verifier-2B. The original candidate set, winner, and low-score branch are frozen. For original max score <= 0.875 the cached zoom + 3 result is used. Otherwise the verifier winner replaces the Actor point only if its score exceeds the exact Actor score by strictly more than 2. UI-Vision accuracy averages three categories. Pro uses the previous 956 records. OSWorld-G includes all 564 records.

Consistency summarizes 1000 rescored old points. If any differs, both scores for changed decisions and all previously cached language scores are recomputed on this device. Gap describes high-score cases with different predicted coordinates. Threshold is an exploratory delta scan at frozen tau. Lowering tau would require scoring skipped low-score points.

Language compares both instructions on the same two model-produced positions. UI pairs refer to a shared target. GP pairs swap targets. Preference for a model's own proposal is not target accuracy. Centers alone uses labeled target and distractor centers for a separate diagnostic. Ties are never counted as strict wins. No per-example artifacts are published.
