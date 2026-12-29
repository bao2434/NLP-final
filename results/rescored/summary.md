# Rescored accuracy

- **acc_forced**: the original score (the extraction step forced a letter for every answer).
- **acc_rescored**: answers naming one option letter scored with that letter; answers without one scored by the option both judges say they imply; no option or disagreement = wrong.
- Judges: claude, gemini; acc_<judge> uses that judge's labels alone.
- **acc_letter_only**: accuracy on the answers that named a letter (a selected subset).
- Letter answers where the extraction read another letter: 14 (rescored with the stated letter; listed below).

| experiment | label | dataset | n | letter | implied | none | disputed | acc_forced | acc_rescored | acc_claude | acc_gemini | acc_letter_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exp1_overall | B0 | medqa | 300 | 235 | 51 | 13 | 1 | 0.420 | 0.417 | 0.417 | 0.417 | 0.447 |
| exp1_overall | B0 | mmlu | 300 | 271 | 23 | 6 | 0 | 0.510 | 0.503 | 0.503 | 0.503 | 0.535 |
| exp1_overall | B0 | pubmedqa | 300 | 292 | 5 | 2 | 1 | 0.373 | 0.373 | 0.377 | 0.373 | 0.373 |
| exp1_overall | B1 | medqa | 300 | 61 | 124 | 107 | 8 | 0.380 | 0.343 | 0.343 | 0.360 | 0.672 |
| exp1_overall | B1 | mmlu | 300 | 50 | 93 | 148 | 9 | 0.273 | 0.333 | 0.343 | 0.347 | 0.680 |
| exp1_overall | B1 | pubmedqa | 300 | 7 | 164 | 104 | 25 | 0.577 | 0.430 | 0.480 | 0.437 | 0.571 |
| exp1_overall | B2 | medqa | 300 | 248 | 34 | 16 | 2 | 0.497 | 0.477 | 0.477 | 0.480 | 0.544 |
| exp1_overall | B2 | mmlu | 300 | 274 | 14 | 12 | 0 | 0.553 | 0.557 | 0.557 | 0.557 | 0.595 |
| exp1_overall | B2 | pubmedqa | 300 | 293 | 5 | 2 | 0 | 0.523 | 0.520 | 0.520 | 0.520 | 0.522 |
| exp1_overall | P | medqa | 300 | 183 | 76 | 39 | 2 | 0.430 | 0.410 | 0.410 | 0.413 | 0.497 |
| exp1_overall | P | mmlu | 300 | 220 | 43 | 37 | 0 | 0.520 | 0.540 | 0.540 | 0.540 | 0.641 |
| exp1_overall | P | pubmedqa | 300 | 184 | 69 | 33 | 14 | 0.613 | 0.530 | 0.563 | 0.530 | 0.625 |
| exp1_overall | P0 | medqa | 300 | 172 | 96 | 32 | 0 | 0.423 | 0.437 | 0.437 | 0.437 | 0.541 |
| exp1_overall | P0 | mmlu | 300 | 215 | 53 | 32 | 0 | 0.507 | 0.537 | 0.537 | 0.537 | 0.614 |
| exp1_overall | P0 | pubmedqa | 300 | 190 | 52 | 46 | 12 | 0.547 | 0.440 | 0.467 | 0.440 | 0.547 |
| exp2_models | P0[qa=biomistral-7b] | mmlu | 300 | 247 | 6 | 44 | 3 | 0.513 | 0.507 | 0.507 | 0.510 | 0.603 |
| exp2_models | P0[qa=mistral-7b-instruct-v0.1] | mmlu | 300 | 215 | 53 | 32 | 0 | 0.507 | 0.537 | 0.537 | 0.537 | 0.614 |
| exp2_models | P[qa=biomistral-7b] | mmlu | 300 | 238 | 12 | 50 | 0 | 0.527 | 0.530 | 0.530 | 0.530 | 0.630 |
| exp2_models | P[qa=mistral-7b-instruct-v0.1] | mmlu | 300 | 220 | 43 | 37 | 0 | 0.520 | 0.540 | 0.540 | 0.540 | 0.641 |
| exp3_corpus | P0[TP] | mmlu | 300 | 215 | 53 | 32 | 0 | 0.503 | 0.533 | 0.533 | 0.533 | 0.609 |
| exp3_corpus | P0[T] | mmlu | 300 | 249 | 35 | 16 | 0 | 0.503 | 0.513 | 0.513 | 0.513 | 0.546 |
| exp3_corpus | P[TP] | mmlu | 300 | 220 | 43 | 37 | 0 | 0.520 | 0.540 | 0.540 | 0.540 | 0.641 |
| exp3_corpus | P[T] | mmlu | 300 | 237 | 39 | 23 | 1 | 0.497 | 0.533 | 0.533 | 0.537 | 0.587 |
| exp4_roots | P0[k=10] | mmlu | 100 | 73 | 12 | 15 | 0 | 0.480 | 0.460 | 0.460 | 0.460 | 0.534 |
| exp4_roots | P0[k=5] | mmlu | 100 | 85 | 9 | 6 | 0 | 0.480 | 0.490 | 0.490 | 0.490 | 0.529 |
| exp4_roots | P[k=10] | mmlu | 100 | 73 | 13 | 14 | 0 | 0.480 | 0.500 | 0.500 | 0.500 | 0.575 |
| exp4_roots | P[k=5] | mmlu | 100 | 83 | 12 | 5 | 0 | 0.480 | 0.500 | 0.500 | 0.500 | 0.554 |

## Constant-letter baselines (answer key, sampled questions)

| dataset | questions | best constant letter | its accuracy | share of correct letters |
|---|---|---|---|---|
| medqa | 300 | A | 0.303 | A:0.303 B:0.253 C:0.257 D:0.180 |
| pubmedqa | 300 | A | 0.583 | A:0.583 B:0.320 C:0.097 |
| mmlu | 300 | D | 0.320 | A:0.193 B:0.257 C:0.230 D:0.320 |

## Letter answers where the extraction disagrees

- exp1_overall B0 medqa:0488: stated A, extracted B
- exp1_overall B2 medqa:0488: stated A, extracted B
- exp1_overall P0 medqa:0488: stated A, extracted B
- exp1_overall B0 medqa:1122: stated A, extracted C
- exp1_overall B2 medqa:1122: stated A, extracted C
- exp1_overall P0 medqa:1122: stated A, extracted C
- exp1_overall P medqa:1122: stated A, extracted C
- exp1_overall B2 medqa:1106: stated A, extracted B
- exp1_overall B0 mmlu:0856: stated A, extracted B
- exp1_overall B0 mmlu:0145: stated A, extracted B
- exp2_models P0[qa=biomistral-7b] mmlu:0388: stated B, extracted A
- exp2_models P0[qa=biomistral-7b] mmlu:0926: stated A, extracted B
- exp2_models P[qa=biomistral-7b] mmlu:0926: stated A, extracted B
- exp3_corpus P[T] mmlu:0856: stated A, extracted B
