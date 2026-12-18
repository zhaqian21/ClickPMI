# GUI grounding results · 16/16 complete

| Dataset | GUI-Actor | Actor | Verifier | Adaptive crop | +3 | +5 | +3 vs Verifier (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| ScreenSpot-Pro | Qwen2-2B | 38.39% | 41.32% | 43.62% | 44.04% | 43.93% | +2.72 |
| ScreenSpot-Pro | Qwen2-7B | 42.99% | 45.92% | 47.38% | 47.49% | 47.49% | +1.57 |
| ScreenSpot-Pro | Qwen2.5-3B | 43.10% | 46.55% | 48.95% | 48.85% | 48.85% | +2.30 |
| ScreenSpot-Pro | Qwen2.5-7B | 47.28% | 48.54% | 50.94% | 51.15% | 51.05% | +2.62 |
| ScreenSpot-v2 | Qwen2-2B | 88.68% | 89.62% | 89.70% | 90.02% | 90.02% | +0.39 |
| ScreenSpot-v2 | Qwen2-7B | 90.33% | 90.49% | 90.49% | 90.57% | 90.57% | +0.08 |
| ScreenSpot-v2 | Qwen2.5-3B | 90.33% | 91.04% | 90.57% | 90.80% | 90.88% | -0.24 |
| ScreenSpot-v2 | Qwen2.5-7B | 93.08% | 93.16% | 92.85% | 92.69% | 92.69% | -0.47 |
| OSWorld-G | Qwen2-2B | 40.60% | 39.36% | 40.60% | 40.78% | 40.96% | +1.42 |
| OSWorld-G | Qwen2-7B | 45.04% | 42.73% | 43.79% | 43.44% | 43.62% | +0.71 |
| OSWorld-G | Qwen2.5-3B | 45.92% | 42.73% | 43.79% | 43.79% | 43.62% | +1.06 |
| OSWorld-G | Qwen2.5-7B | 48.76% | 44.68% | 43.97% | 43.62% | 43.62% | -1.06 |
| UI-Vision | Qwen2-2B | 17.67% | 18.64% | 19.99% | 20.20% | 20.09% | +1.57 |
| UI-Vision | Qwen2-7B | 21.03% | 21.40% | 22.62% | 22.66% | 22.62% | +1.26 |
| UI-Vision | Qwen2.5-3B | 22.05% | 20.97% | 21.94% | 21.94% | 21.91% | +0.97 |
| UI-Vision | Qwen2.5-7B | 24.00% | 22.98% | 24.28% | 23.98% | 23.90% | +1.00 |

The verifier reranks up to five candidates. +3 and +5 add candidates from a second scale after adaptive cropping. A dash indicates a pending evaluation.

ScreenSpot-Pro uses 956 deduplicated examples. The 2B run informed method selection. ScreenSpot-v2 uses 1,272 examples. OSWorld-G includes all 564 tasks, including 54 refusals counted as misses. UI-Vision reports the unweighted mean across basic (1,772), functional (1,772) and spatial (1,935) grounding examples.

[All variants](ClickPMI-Main.csv) · [Hit counts](counts.json)

Hit counts follow the CSV method order. Within each block the models follow the order above. Rows 7–10, 11–14 and 15–18 cover the first three benchmarks. Rows 25–28 cover the overlapping OSWorld-G clickable subset. Rows 32–35, 36–39 and 40–43 cover the three UI-Vision groups.

[Subset results](Breakdown.csv)
