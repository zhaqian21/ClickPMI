# ClickPMI extended evaluation

[Summary.csv](Summary.csv) contains percentages. Only 4/4 rows cover the entire split. The rows in [counts.json](counts.json) give the sample count followed by the ten hit counts in CSV order.

All runs use GUI-Actor-Verifier-2B and the frozen 0.875 logit-margin gate. Actor is the first actor prediction. Base reranks five candidates. Local adds one crop, medium_only adds five full-screen multiscale points, tight uses the adaptive crop, and plus1 through plus5 add that many multiscale points to tight.

WinDeskGround uses the single-window baseline and L1 through L5 separately (1,356 queries per split). GUI-Primitives uses 994 items including UI-Vision-derived images and synthetic images. Clean denotes human_verified_clean. Both_correct requires both items of a pair to hit. Distractor is the percentage hitting the distractor box (lower is better). All other rates use inclusive target boxes. GUI-Primitives overlaps UI-Vision and should be interpreted as a diagnostic.
