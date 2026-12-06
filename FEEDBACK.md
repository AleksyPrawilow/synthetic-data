# Feedback — Synthetic Data Generation with Diffusion Models

Reviewed commit: `f2a1efd`

- Meeting 5 is missing: the final comparison is empty and there is no technical report (max. 4 pages).
- Meeting 3: the chosen runs have no test results and a plot referenced in the text doesn't exist. Add sweep plots with the baselines and the Meeting 2 pool, and example images for how close synthetic images should be.
- Meeting 2: you tested all pools and chose one by its test result. Choose on validation, test only the chosen pool, and name failure types with example images.
- Meeting 4: each comparison changes two things because the prompt changes too. Keep the prompt fixed, and add the cat-unchanged check, failure frequencies, a shortcut check and plots against earlier methods.
- Don't claim a synthetic pool beats the baselines when the difference is well within the seed spread.
