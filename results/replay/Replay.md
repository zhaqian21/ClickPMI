# Frozen Actor retention replay

Main.csv keeps the original 16 rows and adds only complete splits. Progress.csv tracks the 58 additional model/split combinations. counts.json contains aggregate hit counts for new shards. Each new accuracy is 100 times total hits divided by total queries. GUI-Primitives uses all 994 queries. Each WinDeskGround condition uses 1356 queries. Targets repeat across conditions.

gap1, gap2 and gap4 switch to the verifier above a strict logit margin of 1, 2 or 4. adaptive uses 1 + 3pA. model_adaptive uses 1 + pA for 2B and 3 + pA for 7B. A dash denotes an undefined 3B model-specific rule. pA is the sigmoid score at the nearest base candidate. fusion uses the frozen probability weighting. exact and 5px require the reference candidate to coincide with the Actor or lie within five pixels. zoom uses plus3 when the best base logit margin is at most 0.875 and applies the named rule otherwise. All methods reuse the original candidates.
