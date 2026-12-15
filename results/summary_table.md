### Reasoning (Ouro-Thinking, 16 samples/problem, max 30720 new tokens, strict grading, τ=1.0 unless stated)

| model | benchmark | arm | Ouro paper p@1 / p@10 | LoopCD paper p@1 / p@10 (Δ p@1) | ours p@1 (Δ [CI]) | ours p@10 (Δ [CI]) | ours cut off |
|---|---|---|---|---|---|---|---|
| 1.4B-T | AIME 2024 | none | 65.0 / 83.3 | 50.83 / 80.33 | 57.92 | 81.25 | 7.1% |
| 1.4B-T | AIME 2024 | fixed 0.5 | – | 56.88 / 84.82 (+6.05) | 54.37 (-3.54 [-8.54, +0.62]) | 82.38 (+1.13 [-3.87, +6.55]) | 5.6% |
| 1.4B-T | AIME 2024 | adaptive 1.0 | – | 59.17 / 88.19 (+8.34) | 56.04 (-1.88 [-6.67, +2.71]) | 84.17 (+2.92 [-5.83, +11.25]) | 5.8% |
| 1.4B-T | AIME 2025 | none | 46.3 / 73.3 | 38.96 / 68.09 | 42.08 | 68.16 | 10.4% |
| 1.4B-T | AIME 2025 | fixed 0.5 | – | 46.25 / 69.23 (+7.29) | 46.25 (+4.17 [-0.42, +9.17]) | 69.43 (+1.27 [-7.78, +9.88]) | 4.8% |
| 1.4B-T | AIME 2025 | adaptive 1.0 | – | 47.08 / 70.30 (+8.12) | 40.62 (-1.46 [-6.87, +3.54]) | 61.66 (-6.50 [-17.01, +2.58]) | 8.3% |
| 1.4B-T | OlympiadBench | none | 71.6 / – | 61.27 / 76.69 | 69.07 | 84.54 | 4.8% |
| 1.4B-T | OlympiadBench | fixed 0.5 | – | 63.75 / 78.66 (+2.48) | 71.09 (+2.01 [+1.24, +2.76]) | 85.92 (+1.39 [+0.14, +2.66]) | 2.1% |
| 1.4B-T | OlympiadBench | adaptive 1.0 | – | 63.48 / 78.99 (+2.21) | 71.47 (+2.39 [+1.59, +3.20]) | 87.27 (+2.73 [+1.46, +4.04]) | 3.6% |
| 1.4B-T | AIME 2026 (held out) | none | – | – | 48.12 | 73.04 | 9.8% |
| 1.4B-T | AIME 2026 (held out) | fixed 0.5 | – | – | 52.71 (+4.58 [+1.04, +8.33]) | 79.20 (+6.16 [-0.08, +15.51]) | 3.8% |
| 1.4B-T | AIME 2026 (held out) | adaptive 1.0 | – | – | 51.25 (+3.12 [-2.08, +8.96]) | 80.27 (+7.23 [+0.05, +16.34]) | 7.1% |
| 1.4B-T | HMMT Feb25 (held out) | none | – | – | 28.33 | 54.95 | 7.3% |
| 1.4B-T | HMMT Feb25 (held out) | fixed 0.5 | – | – | 31.67 (+3.33 [-0.42, +7.29]) | 50.00 (-4.95 [-16.20, +5.83]) | 2.1% |
| 1.4B-T | HMMT Feb25 (held out) | adaptive 1.0 | – | – | 31.67 (+3.33 [-1.46, +8.75]) | 52.32 (-2.63 [-14.20, +8.57]) | 4.6% |
| 1.4B-T | AMC23 (held out) | none | – | – | 86.25 | 94.89 | 4.4% |
| 1.4B-T | AMC23 (held out) | fixed 0.5 | – | – | 91.09 (+4.84 [+0.94, +9.69]) | 97.48 (+2.59 [+0.00, +7.64]) | 2.0% |
| 1.4B-T | AMC23 (held out) | adaptive 1.0 | – | – | 90.78 (+4.53 [+1.41, +8.28]) | 96.56 (+1.67 [+0.00, +4.89]) | 2.8% |
| 1.4B-T | MATH-500 (held out) | none | – | – | 93.36 | 98.60 | 1.4% |
| 1.4B-T | MATH-500 (held out) | fixed 0.5 | – | – | 94.25 (+0.89 [+0.26, +1.51]) | 98.56 (-0.04 [-0.62, +0.54]) | 0.4% |
| 1.4B-T | MATH-500 (held out) | adaptive 1.0 | – | – | 94.05 (+0.69 [+0.10, +1.29]) | 98.69 (+0.09 [-0.46, +0.64]) | 0.6% |
| 2.6B-T | AIME 2024 | none | 64.7 / 90.0 | 61.88 / 82.65 | 66.04 | 87.89 | 8.5% |
| 2.6B-T | AIME 2024 | fixed 0.5 | – | 70.62 / 88.33 (+8.74) | 72.92 (+6.88 [+1.67, +12.29]) | 86.64 (-1.25 [-6.11, +1.67]) | 1.7% |
| 2.6B-T | AIME 2024 | adaptive 1.5 | – | 73.33 / 88.33 (+11.45) | 73.33 (+7.29 [+3.13, +11.88]) | 88.72 (+0.83 [+0.00, +2.05]) | 2.7% |
| 2.6B-T | AIME 2024 | none τ=0.3 | – | – | 61.46 (-4.58 [-10.21, +0.83]) | 86.13 (-1.76 [-5.04, +0.59]) | 27.7% |
| 2.6B-T | AIME 2024 | none τ=0.7 | – | – | 62.29 (-3.75 [-8.75, +1.46]) | 87.08 (-0.81 [-3.67, +1.25]) | 16.5% |
| 2.6B-T | AIME 2024 | none τ=1.2 | – | – | 66.67 (+0.63 [-2.50, +3.76]) | 86.49 (-1.40 [-6.25, +1.47]) | 4.8% |
| 2.6B-T | AIME 2025 | none | 50.3 / 76.7 | 49.58 / 75.95 | 50.62 | 82.23 | 9.8% |
| 2.6B-T | AIME 2025 | fixed 0.5 | – | 58.33 / 81.21 (+8.75) | 57.29 (+6.67 [+2.08, +11.88]) | 80.68 (-1.55 [-8.21, +4.95]) | 3.1% |
| 2.6B-T | AIME 2025 | adaptive 1.5 | – | 56.88 / 79.53 (+7.30) | 59.79 (+9.17 [+4.17, +14.38]) | 84.11 (+1.88 [-4.44, +8.37]) | 2.7% |
| 2.6B-T | AIME 2025 | none τ=0.3 | – | – | 47.50 (-3.13 [-8.75, +2.08]) | 72.76 (-9.47 [-19.00, -1.69]) | 32.1% |
| 2.6B-T | AIME 2025 | none τ=0.7 | – | – | 50.21 (-0.42 [-5.62, +4.79]) | 76.21 (-6.02 [-13.08, +0.14]) | 21.9% |
| 2.6B-T | AIME 2025 | none τ=1.2 | – | – | 53.96 (+3.33 [-0.83, +7.71]) | 78.33 (-3.90 [-12.26, +4.32]) | 4.8% |
| 2.6B-T | OlympiadBench | none | 76.4 / – | 64.05 / 78.22 | 73.56 | 86.48 | 5.0% |
| 2.6B-T | OlympiadBench | fixed 0.5 | – | 66.66 / 79.52 (+2.61) | 76.08 (+2.51 [+1.67, +3.37]) | 88.10 (+1.62 [+0.40, +2.87]) | 0.9% |
| 2.6B-T | OlympiadBench | adaptive 1.5 | – | 67.29 / 80.08 (+3.24) | 76.48 (+2.92 [+2.07, +3.76]) | 88.45 (+1.97 [+0.77, +3.21]) | 1.2% |
| 2.6B-T | AIME 2026 (held out) | none | – | – | 57.71 | 83.63 | 7.9% |
| 2.6B-T | AIME 2026 (held out) | fixed 0.5 | – | – | 65.62 (+7.92 [+3.54, +12.71]) | 89.46 (+5.83 [-0.18, +13.08]) | 3.3% |
| 2.6B-T | AIME 2026 (held out) | adaptive 1.5 | – | – | 66.88 (+9.17 [+3.33, +15.83]) | 83.21 (-0.41 [-5.83, +4.17]) | 3.1% |
| 2.6B-T | HMMT Feb25 (held out) | none | – | – | 33.54 | 61.96 | 8.5% |
| 2.6B-T | HMMT Feb25 (held out) | fixed 0.5 | – | – | 39.58 (+6.04 [+0.42, +12.29]) | 63.46 (+1.50 [-8.37, +10.38]) | 1.5% |
| 2.6B-T | HMMT Feb25 (held out) | adaptive 1.5 | – | – | 42.50 (+8.96 [+3.75, +15.21]) | 66.10 (+4.14 [+0.25, +9.39]) | 1.2% |
| 2.6B-T | AMC23 (held out) | none | – | – | 94.22 | 99.91 | 1.7% |
| 2.6B-T | AMC23 (held out) | fixed 0.5 | – | – | 94.84 (+0.63 [-0.78, +2.19]) | 99.69 (-0.22 [-0.67, +0.00]) | 0.6% |
| 2.6B-T | AMC23 (held out) | adaptive 1.5 | – | – | 95.62 (+1.41 [-0.32, +3.44]) | 100.00 (+0.09 [+0.00, +0.26]) | 0.3% |
| 2.6B-T | MATH-500 (held out) | none | – | – | 94.79 | 99.29 | 1.2% |
| 2.6B-T | MATH-500 (held out) | fixed 0.5 | – | – | 95.85 (+1.06 [+0.43, +1.70]) | 98.80 (-0.49 [-1.12, -0.00]) | 0.2% |
| 2.6B-T | MATH-500 (held out) | adaptive 1.5 | – | – | 96.05 (+1.26 [+0.66, +1.89]) | 99.26 (-0.03 [-0.52, +0.30]) | 0.2% |

p@1 = share of correct samples, averaged over problems (mean over 16 samples per problem); p@10 = unbiased pass@k estimator from the 16 samples.
Δ = ours vs our own unguided τ=1.0 run of the same model/benchmark (not vs the papers), also for the τ rows; [95% paired bootstrap CI]: resample problems with replacement (same problems for both runs), 10k draws. LoopCD Δ = their guided − their unguided.
Ouro paper uses its own (LLM-judge) evaluation and states no token budget; LoopCD states neither.

#### Guided vs the best unguided temperature (2.6B-T, AIME 2024/2025)

| model | benchmark | best unguided τ | its p@1 | arm | guided p@1 | Δ vs best τ [CI] |
|---|---|---|---|---|---|---|
| 2.6B-T | AIME 2024 | 1.2 | 66.67 | fixed 0.5 | 72.92 | +6.25 [+1.46, +11.04] |
| 2.6B-T | AIME 2024 | 1.2 | 66.67 | adaptive 1.5 | 73.33 | +6.67 [+3.33, +10.21] |
| 2.6B-T | AIME 2025 | 1.2 | 53.96 | fixed 0.5 | 57.29 | +3.33 [-1.04, +8.13] |
| 2.6B-T | AIME 2025 | 1.2 | 53.96 | adaptive 1.5 | 59.79 | +5.83 [+0.21, +11.25] |

Best τ of 0.3 / 0.7 / 1.0 / 1.2 by p@1, picked after seeing the results (favors the unguided side); same paired bootstrap.

### Multiple choice (base models, lm-eval log-likelihood, bf16)

| model | task | metric | n | arm | Ouro paper | LoopCD paper (Δ) | ours (Δ [CI]) |
|---|---|---|---|---|---|---|---|
| 1.4B | arc_challenge 25-shot | acc_norm | 1172 | none | 60.92 | 60.41 | 60.24 |
| 1.4B | arc_challenge 25-shot | acc_norm | 1172 | fixed 0.5 | – | 62.29 (+1.88) | 61.95 (+1.71 [+0.34, +3.07]) |
| 1.4B | arc_challenge 25-shot | acc_norm | 1172 | adaptive 1.0 | – | 61.69 (+1.28) | 61.77 (+1.54 [+0.08, +3.07]) |
| 1.4B | arc_easy 8-shot | acc_norm | 2376 | none | 83.96 | 84.09 | 84.09 |
| 1.4B | arc_easy 8-shot | acc_norm | 2376 | fixed 0.5 | – | 84.39 (+0.30) | 84.18 (+0.08 [-0.59, +0.80]) |
| 1.4B | arc_easy 8-shot | acc_norm | 2376 | adaptive 1.0 | – | 84.26 (+0.17) | 84.18 (+0.08 [-0.72, +0.88]) |
| 1.4B | hellaswag 10-shot | acc_norm | 10042 | none | 74.29 | 74.48 | 74.35 |
| 1.4B | hellaswag 10-shot | acc_norm | 10042 | fixed 0.5 | – | 75.30 (+0.82) | 75.21 (+0.87 [+0.48, +1.25]) |
| 1.4B | hellaswag 10-shot | acc_norm | 10042 | adaptive 1.0 | – | 75.57 (+1.09) | 75.64 (+1.29 [+0.81, +1.78]) |
| 1.4B | mmlu 5-shot | acc | 14042 | none | 67.45 | 44.45 | 67.49 |
| 1.4B | mmlu 5-shot | acc | 14042 | fixed 0.5 | – | 45.35 (+0.90) | 67.01 (-0.48 [-0.88, -0.08]) |
| 1.4B | mmlu 5-shot | acc | 14042 | adaptive 1.0 | – | 45.67 (+1.22) | 66.71 (-0.78 [-1.22, -0.33]) |
| 1.4B | mmlu_continuation 5-shot | acc | 14042 | none | – | 44.45 | 44.99 |
| 1.4B | mmlu_continuation 5-shot | acc | 14042 | fixed 0.5 | – | 45.35 (+0.90) | 45.85 (+0.85 [+0.51, +1.20]) |
| 1.4B | mmlu_continuation 5-shot | acc | 14042 | adaptive 1.0 | – | 45.67 (+1.22) | 45.95 (+0.96 [+0.54, +1.37]) |
| 1.4B | piqa 0-shot | acc_norm | 1838 | none | – | 78.51 | 78.56 |
| 1.4B | piqa 0-shot | acc_norm | 1838 | fixed 0.5 | – | 79.05 (+0.54) | 79.00 (+0.44 [-0.33, +1.20]) |
| 1.4B | piqa 0-shot | acc_norm | 1838 | adaptive 1.0 | – | 78.73 (+0.22) | 79.11 (+0.54 [-0.38, +1.47]) |
| 1.4B | sciq 0-shot | acc_norm | 1000 | none | – | 94.70 | 94.70 |
| 1.4B | sciq 0-shot | acc_norm | 1000 | fixed 0.5 | – | 95.30 (+0.60) | 95.30 (+0.60 [+0.00, +1.30]) |
| 1.4B | sciq 0-shot | acc_norm | 1000 | adaptive 1.0 | – | 95.20 (+0.50) | 95.20 (+0.50 [-0.10, +1.20]) |
| 1.4B | winogrande 5-shot | acc | 1267 | none | 72.30 | 70.80 | 71.11 |
| 1.4B | winogrande 5-shot | acc | 1267 | fixed 0.5 | – | 69.85 (-0.95) | 70.24 (-0.87 [-2.37, +0.63]) |
| 1.4B | winogrande 5-shot | acc | 1267 | adaptive 1.0 | – | 68.35 (-2.45) | 68.03 (-3.08 [-4.97, -1.18]) |
| 1.4B | boolq 0-shot (held out) | acc | 3270 | none | – | – | 79.94 |
| 1.4B | boolq 0-shot (held out) | acc | 3270 | fixed 0.5 | – | – | 79.51 (-0.43 [-0.95, +0.09]) |
| 1.4B | boolq 0-shot (held out) | acc | 3270 | adaptive 1.0 | – | – | 79.11 (-0.83 [-1.47, -0.18]) |
| 1.4B | commonsense_qa 0-shot (held out) | acc | 1221 | none | – | – | 63.23 |
| 1.4B | commonsense_qa 0-shot (held out) | acc | 1221 | fixed 0.5 | – | – | 63.55 (+0.33 [-1.39, +2.05]) |
| 1.4B | commonsense_qa 0-shot (held out) | acc | 1221 | adaptive 1.0 | – | – | 63.31 (+0.08 [-1.88, +2.05]) |
| 1.4B | copa 0-shot (held out) | acc | 100 | none | – | – | 80.00 |
| 1.4B | copa 0-shot (held out) | acc | 100 | fixed 0.5 | – | – | 82.00 (+2.00 [-2.00, +6.00]) |
| 1.4B | copa 0-shot (held out) | acc | 100 | adaptive 1.0 | – | – | 82.00 (+2.00 [-2.00, +6.00]) |
| 1.4B | openbookqa 0-shot (held out) | acc_norm | 500 | none | – | – | 41.40 |
| 1.4B | openbookqa 0-shot (held out) | acc_norm | 500 | fixed 0.5 | – | – | 42.00 (+0.60 [-1.20, +2.40]) |
| 1.4B | openbookqa 0-shot (held out) | acc_norm | 500 | adaptive 1.0 | – | – | 42.20 (+0.80 [-1.40, +3.00]) |
| 1.4B | social_iqa 0-shot (held out) | acc | 1954 | none | – | – | 42.94 |
| 1.4B | social_iqa 0-shot (held out) | acc | 1954 | fixed 0.5 | – | – | 43.55 (+0.61 [-0.31, +1.59]) |
| 1.4B | social_iqa 0-shot (held out) | acc | 1954 | adaptive 1.0 | – | – | 43.60 (+0.67 [-0.41, +1.79]) |
| 2.6B | arc_challenge 25-shot | acc_norm | 1172 | none | 66.38 | 66.21 | 66.55 |
| 2.6B | arc_challenge 25-shot | acc_norm | 1172 | fixed 0.5 | – | 68.60 (+2.39) | 68.60 (+2.05 [+0.60, +3.50]) |
| 2.6B | arc_challenge 25-shot | acc_norm | 1172 | adaptive 1.0 | – | 69.71 (+3.50) | 69.37 (+2.82 [+1.19, +4.52]) |
| 2.6B | arc_easy 8-shot | acc_norm | 2376 | none | 86.95 | 88.01 | 88.13 |
| 2.6B | arc_easy 8-shot | acc_norm | 2376 | fixed 0.5 | – | 89.10 (+1.09) | 88.93 (+0.80 [+0.21, +1.39]) |
| 2.6B | arc_easy 8-shot | acc_norm | 2376 | adaptive 1.0 | – | 89.02 (+1.01) | 88.80 (+0.67 [-0.13, +1.43]) |
| 2.6B | hellaswag 10-shot | acc_norm | 10042 | none | 79.56 | 79.52 | 79.39 |
| 2.6B | hellaswag 10-shot | acc_norm | 10042 | fixed 0.5 | – | 81.07 (+1.55) | 81.07 (+1.68 [+1.29, +2.07]) |
| 2.6B | hellaswag 10-shot | acc_norm | 10042 | adaptive 1.0 | – | 81.66 (+2.14) | 81.72 (+2.33 [+1.85, +2.81]) |
| 2.6B | mmlu 5-shot | acc | 14042 | none | 74.60 | 51.09 | 74.39 |
| 2.6B | mmlu 5-shot | acc | 14042 | fixed 0.5 | – | 51.82 (+0.73) | 74.27 (-0.12 [-0.46, +0.21]) |
| 2.6B | mmlu 5-shot | acc | 14042 | adaptive 1.0 | – | 52.30 (+1.21) | 73.97 (-0.42 [-0.80, -0.04]) |
| 2.6B | mmlu_continuation 5-shot | acc | 14042 | none | – | 51.09 | 51.17 |
| 2.6B | mmlu_continuation 5-shot | acc | 14042 | fixed 0.5 | – | 51.82 (+0.73) | 52.00 (+0.83 [+0.45, +1.22]) |
| 2.6B | mmlu_continuation 5-shot | acc | 14042 | adaptive 1.0 | – | 52.30 (+1.21) | 52.29 (+1.12 [+0.68, +1.55]) |
| 2.6B | piqa 0-shot | acc_norm | 1838 | none | – | 80.25 | 80.03 |
| 2.6B | piqa 0-shot | acc_norm | 1838 | fixed 0.5 | – | 80.74 (+0.49) | 80.52 (+0.49 [-0.33, +1.31]) |
| 2.6B | piqa 0-shot | acc_norm | 1838 | adaptive 1.0 | – | 80.69 (+0.44) | 81.01 (+0.98 [-0.05, +2.01]) |
| 2.6B | sciq 0-shot | acc_norm | 1000 | none | – | 94.20 | 94.20 |
| 2.6B | sciq 0-shot | acc_norm | 1000 | fixed 0.5 | – | 94.60 (+0.40) | 94.80 (+0.60 [-0.10, +1.40]) |
| 2.6B | sciq 0-shot | acc_norm | 1000 | adaptive 1.0 | – | 94.30 (+0.10) | 94.40 (+0.20 [-0.60, +1.00]) |
| 2.6B | winogrande 5-shot | acc | 1267 | none | 75.53 | 77.66 | 77.58 |
| 2.6B | winogrande 5-shot | acc | 1267 | fixed 0.5 | – | 76.87 (-0.79) | 76.95 (-0.63 [-2.05, +0.79]) |
| 2.6B | winogrande 5-shot | acc | 1267 | adaptive 1.0 | – | 75.93 (-1.73) | 76.40 (-1.18 [-3.08, +0.71]) |
| 2.6B | boolq 0-shot (held out) | acc | 3270 | none | – | – | 83.12 |
| 2.6B | boolq 0-shot (held out) | acc | 3270 | fixed 0.5 | – | – | 81.62 (-1.50 [-2.29, -0.67]) |
| 2.6B | boolq 0-shot (held out) | acc | 3270 | adaptive 1.0 | – | – | 81.16 (-1.96 [-2.78, -1.13]) |
| 2.6B | commonsense_qa 0-shot (held out) | acc | 1221 | none | – | – | 70.43 |
| 2.6B | commonsense_qa 0-shot (held out) | acc | 1221 | fixed 0.5 | – | – | 65.60 (-4.83 [-6.39, -3.36]) |
| 2.6B | commonsense_qa 0-shot (held out) | acc | 1221 | adaptive 1.0 | – | – | 63.47 (-6.96 [-8.76, -5.08]) |
| 2.6B | copa 0-shot (held out) | acc | 100 | none | – | – | 82.00 |
| 2.6B | copa 0-shot (held out) | acc | 100 | fixed 0.5 | – | – | 80.00 (-2.00 [-6.00, +2.00]) |
| 2.6B | copa 0-shot (held out) | acc | 100 | adaptive 1.0 | – | – | 82.00 (+0.00 [-5.00, +5.00]) |
| 2.6B | openbookqa 0-shot (held out) | acc_norm | 500 | none | – | – | 44.00 |
| 2.6B | openbookqa 0-shot (held out) | acc_norm | 500 | fixed 0.5 | – | – | 45.20 (+1.20 [-0.40, +3.00]) |
| 2.6B | openbookqa 0-shot (held out) | acc_norm | 500 | adaptive 1.0 | – | – | 45.00 (+1.00 [-1.20, +3.40]) |
| 2.6B | social_iqa 0-shot (held out) | acc | 1954 | none | – | – | 45.45 |
| 2.6B | social_iqa 0-shot (held out) | acc | 1954 | fixed 0.5 | – | – | 46.88 (+1.43 [+0.31, +2.56]) |
| 2.6B | social_iqa 0-shot (held out) | acc | 1954 | adaptive 1.0 | – | – | 45.80 (+0.36 [-0.92, +1.69]) |

Δ = ours vs our own unguided run; [95% paired bootstrap CI over questions, 10k draws].
mmlu = standard lm-eval MMLU (answer letter scored); mmlu_continuation = cloze form (answer text scored, acc as lm-eval reports it). LoopCD's MMLU numbers are shown next to both; their unguided scores match the cloze form.
Ouro paper reports CommonsenseQA only 10-shot (Tables 10/11: 75.43 / 81.65), not comparable to our 0-shot.
