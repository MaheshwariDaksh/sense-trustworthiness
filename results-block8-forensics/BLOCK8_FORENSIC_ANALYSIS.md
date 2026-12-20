# Occupancy Estimation: Block 8 Forensic Analysis

**Prepared:** 20 December 2026  
**Dataset:** `Occupancy_Estimation.csv`  
**SHA-256:** `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`

## Executive summary

The uploaded CSV is byte-for-byte consistent with the dataset used in the earlier audit: its SHA-256 matches the supplied `.sha256` sidecar and the prior run's checksum.

The principal finding is a **class-conditional temporal shift** in the later chronological block. In block 8, 199 of 201 class-3-labelled observations occur in one continuous interval from 15:25:48 to 17:08:26 on 10 January 2018. During most of that interval, three light channels are far below their training/validation class-3 levels while CO₂ rises over time. PIR activity remains common, which is consistent with an occupied room but does not distinguish occupancy count 2 from 3.

The baseline models learned to rely heavily on CO₂ and light readings to recognise class 3 on the validation block. Those features look very different for class 3 in block 8. This is consistent with the observed collapse in class-3 recall, but it does **not** prove that the sensors were faulty or that the occupancy labels were wrong.

Block 8 has now been inspected repeatedly. Treat it as an **exploratory case study**, not as an untouched final test set for any model or threshold decisions made after this analysis.

## 1. Data and partition checks

The CSV has 10,129 rows and 19 columns. The 15 sensor channels used here exclude `Date`, `Time`, the target `Room_Occupancy_Count`, and `S5_CO2_Slope`. Date/time provide ordering only; the derived CO₂ slope remains excluded because its temporal alignment has not been independently verified.

Recording blocks were reconstructed by starting a new block whenever the gap between consecutive observations was strictly greater than 120 seconds. This recreates the previous eight-block audit:

| Partition | Blocks | Rows | Class support |
|---|---:|---:|---|
| Training | 1–5 | 3,390 | 0: 2,155; 1: 459; 2: 413; 3: 363 |
| Validation | 6 | 1,915 | 0: 1,543; 2: 242; 3: 130 |
| Empty-room diagnostic | 7 | 2,779 | 0: 2,779 |
| Exploratory later block | 8 | 2,045 | 0: 1,751; 2: 93; 3: 201 |

Class 1 is not represented in validation or block 8. There is no evidence from this split about future-block class-1 performance.

## 2. Block 8 is a short sequence of long label runs

Block 8 contains five contiguous target runs:

| Label | Rows | Start | End | Approx. duration |
|---:|---:|---|---|---:|
| 3 | 199 | 10 Jan 15:25:48 | 10 Jan 17:08:26 | 102.6 min |
| 2 | 55 | 10 Jan 17:08:56 | 10 Jan 17:36:31 | 27.6 min |
| 3 | 2 | 10 Jan 17:37:01 | 10 Jan 17:37:32 | 0.5 min |
| 2 | 38 | 10 Jan 17:38:03 | 10 Jan 17:56:56 | 18.9 min |
| 0 | 1,751 | 10 Jan 17:57:27 | 11 Jan 09:00:09 | 902.7 min |

Thus, 199/201 (99.0%) of block-8 class-3 observations belong to the first run. The two later class-3 observations are a brief isolated label run and have quite different light/CO₂ values from the dominant run. Aggregate class-3 summaries are therefore dominated by that first interval.

## 3. Light and CO₂ change within the dominant class-3 run

The next table uses 15-minute medians within the 199-row class-3 run. The class label remains 3 in every bin.

| 10 Jan time bin | Rows | S1 light | S2 light | S3 light | CO₂ |
|---|---:|---:|---:|---:|---:|
| 15:15 | 9 | 10 | 12 | 56 | 370 |
| 15:30 | 29 | 10 | 10 | 53 | 370 |
| 15:45 | 29 | 9 | 9 | 50 | 415 |
| 16:00 | 29 | 7 | 7 | 32 | 475 |
| 16:15 | 29 | 5 | 7 | 24 | 575 |
| 16:30 | 29 | 4 | 5 | 29 | 675 |
| 16:45 | 29 | 3 | 3 | 19 | 740 |
| 17:00 | 16 | 149 | 237 | 182.5 | 780 |

![Light-channel time series](figures/block8_class3_light_time_series.png)

![CO2 time series](figures/block8_class3_co2_time_series.png)

The first seven bins show falling light readings while CO₂ increases. The final bin contains a sharp upward step in all three light channels. The corresponding change occurs before the occupancy label changes from 3 to 2 (the first class-2 row is at 17:08:56).

This pattern could reflect a change in lighting or operating conditions, sensor configuration/calibration, or another environmental/context change. The CSV alone cannot determine which. The CO₂ rise is consistent with accumulation over time, but this dataset does not establish its cause.

## 4. Class-3 features shift sharply between training and block 8

| Feature | Training median | Validation median | Block-8 median |
|---|---:|---:|---:|
| S1 light | 150 | 150 | **7** |
| S2 light | 239 | 235 | **7** |
| S3 light | 180 | 185 | **35** |
| CO₂ | 965 | 915 | **530** |
| S1 temperature | 26.25 | 26.25 | 25.75 |
| S4 temperature | 26.38 | 26.31 | 25.81 |
| S6 PIR | 1 | 0 | 1 |
| S7 PIR | 1 | 0 | 1 |

The largest mean changes, standardized by the **training class-3 standard deviation for that feature**, are:

| Feature | Standardized mean shift (block 8 minus training) |
|---|---:|
| S2 light | -13.87 |
| S1 light | -9.89 |
| S4 temperature | -4.98 |
| S3 light | -3.83 |
| S1 temperature | -2.92 |
| CO₂ | -2.70 |

These values are descriptive effect-size calculations, not inferential test statistics. Very small within-class training dispersion can make standardized shifts large. No p-values are reported because the time-series observations are autocorrelated.

The class-0 and class-2 groups also change on some features, so this is not a claim that only class 3 moves. However, the light-channel shift for class 3 is particularly large and is much stronger than the class-0 light shifts.

![Class-3 light medians across partitions](figures/class3_light_partition_medians.png)

## 5. PIR signals support occupancy, not an exact count

Within block 8:

| Target label | Any PIR active | Both PIR active |
|---:|---:|---:|
| 0 | 0.1% | 0.1% |
| 2 | 83.9% | 58.1% |
| 3 | 78.1% | 44.8% |

The 199-row class-3 run has frequent PIR activity. The class-3 any-PIR rate in block 8 is also close to the class-3 rate in the earlier mixed training block (session 3: 80.8%). PIR therefore provides evidence of movement/occupancy, but its activity rates are similar for class 2 and class 3 and cannot by themselves count people.

This matters because the models' learned class-3 signal is dominated by other channels.

## 6. Feature reliance measured on validation only

I retrained the existing baseline Logistic Regression and Random Forest pipelines using training blocks 1–5, with seeds 17, 31 and 47. I calculated permutation importance on validation block 6 only (five permutations per feature per seed). The score is the mean drop in class-3 recall after shuffling one feature.

| Feature | Logistic regression | Random forest |
|---|---:|---:|
| S5 CO₂ | **0.727** | **0.186** |
| S2 light | **0.684** | **0.173** |
| S1 light | 0.000 | **0.169** |
| S3 light | 0.253 | **0.151** |
| S1 temperature | 0.271 | 0.062 |
| S2 temperature | 0.023 | 0.131 |
| S7 PIR | near 0 | 0.016 |

![Validation permutation importance](figures/validation_class3_permutation_importance.png)

This suggests the models learned strong class-3 cues from CO₂, light and (depending on model) temperature. PIR is much less important for distinguishing class 3 from the other occupied classes. Permutation importance is predictive reliance, not causal attribution; correlated channels can substitute for each other, and the Random Forest importances varied more across seeds.

## 7. The model failure is concentrated in class 3

Across the three seeds, validation class-3 recall was 100% for Logistic Regression and 81.5%–99.2% for Random Forest. On block 8:

- Logistic Regression recall was 3.48% (7/201) for each seed. Its confusion counts for true class 3 were 184 predicted as class 0, 10 as class 2, and 7 correctly as class 3. It predicted class 3 68 times overall, giving 10.3% precision.
- Random Forest recall was 1.49%–1.99% (3–4/201) across seeds. It also predicted 184 of the 201 true class-3 rows as class 0.

In the dominant 199-row class-3 run, Logistic Regression predicted class 3 only six times; Random Forest did so twice for seed 17. In the final 15-minute bin, when the light channels jump upward, both models' average class-3 probabilities rose markedly. This temporal co-movement is consistent with their measured reliance on light/CO₂, but is not proof of a causal mechanism.

The later block was already examined in the earlier results review and in this deeper analysis. It must not be treated as a blind holdout after any further model or threshold changes.

## 8. Interpretation: distribution shift is established; sensor fault is not

The evidence supports these statements:

1. The distribution of light, temperature and CO₂ readings conditional on the class-3 label differs sharply between the earlier blocks and block 8.
2. The models relied heavily on CO₂/light patterns to recognise class 3 in validation.
3. The later block's dominant class-3 run departs from those learned patterns, and model class-3 recall collapses.
4. PIR activity remains common during the class-3 run, suggesting the model's failure is not simply an absence of all occupancy-related signal.

The data do **not** establish whether the underlying cause is sensor drift, a lighting/operating-state change, calibration/configuration differences, label timing/quality, or another environmental variable. A dark room with people present is a possible explanation for low light readings, not a confirmed one. A manual occupancy log and sensor configuration/calibration records would help distinguish these alternatives.

## 9. Recommended next steps

1. **Preserve the block-8 result as an exploratory case study.** Do not tune the models on it and then report the same block as independent test evidence.
2. **Check source context.** Compare the time interval with the original occupancy log, lighting/room operating notes, sensor placement and calibration/configuration history if available.
3. **Stress the features the models actually rely on.** Add controlled drift scenarios for S1_Light, S2_Light and S3_Light (one channel at a time, then a coordinated multi-channel scenario), measured in training-only standard deviations. Run these on the validation partition as a labelled simulation, not as evidence of real-world fault rates.
4. **Test a light-state-robust model hypothesis using training/validation only.** Compare the existing model with a model that has PIR/CO₂ features and light channels handled as context-dependent signals. Keep all preprocessing and model selection inside the training/validation process.
5. **Use external or additional recording blocks for stronger generalisation claims.** This one-room dataset has limited independent recording blocks and no class-1 observations in the later evaluation blocks.

## Reproducibility files

- `summary.json`: key numeric findings and checksum.
- `block8_label_runs.csv`: exact contiguous label runs in block 8.
- `block8_class3_15min_summary.csv`: time-binned sensor summary of the dominant class-3 run.
- `class3_train_vs_block8_feature_shift.csv`: feature-by-feature class-3 distribution changes.
- `validation_permutation_importance.csv`: per-model, per-metric feature importance aggregated across seeds.
- `figures/`: the four charts used above.

