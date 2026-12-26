# Project Architecture

The repository contains several related studies over one chronological occupancy-sensor dataset. Their split details differ by protocol; the diagram below shows the shared dataset boundary and the distinct evaluation streams.

```mermaid
flowchart TD
    A["UCI Room Occupancy CSV"] --> B["Schema validation and data audit"]
    B --> C["15 measured sensor channels"]
    B --> D["Date and Time: chronology only"]
    C --> E["Timestamp-gap blocks (>120 s heuristic)"]
    D --> E
    E --> F["Supervised training: blocks 1–5"]
    E --> G["Validation: block 6"]
    E --> H["Block 7: empty-room diagnostic"]
    E --> I["Block 8: previously inspected exploratory holdout"]
    F --> J["Fit supervised baselines"]
    J --> G
    G --> K["Clean validation and outcome-conditioned lighting sensitivity"]
    E --> L["Protocol-specific sensor-only reference and calibration partitions"]
    L --> M["Label-blind drift and fixed/adaptive reference studies"]
    E --> N["Reference-only unsupervised anomaly and finite-state pilots"]
    H --> O["Post-hoc evaluation, reports and limitations"]
    I --> O
    K --> O
    M --> O
    N --> O
    O --> P["Saved metrics, manifests, figures and research reports"]
```

## Trust boundaries and controls

- The raw UCI CSV is a read-only input; it is downloaded with a checksum guard and is not committed to the repository.
- The target is separated from sensor predictors at load time. `Date` and `Time` are used for ordering only, not as classifier inputs.
- The derived `S5_CO2_Slope` is excluded because its temporal alignment cannot be independently verified from the available documentation.
- Analytical blocks begin after timestamp gaps strictly greater than 120 seconds. This is a reproducible segmentation heuristic, not evidence that blocks are independent sessions.
- Supervised training uses blocks 1–5; block 6 is validation; block 7 is retained as an empty-room diagnostic; block 8 has already been inspected and is exploratory, not a pristine holdout for future model selection.
- Preprocessing is fitted on training data only through scikit-learn pipelines.
- The label-blind monitors receive sensor features and timestamps, not occupancy labels or classifier predictions. Labels are used only for explicitly identified post-hoc evaluation. The lighting sensitivity intervention is separately disclosed as outcome-conditioned because validation labels determine its placement.
- Synthetic missingness, outage and drift interventions are simulated stress tests, not observed physical sensor faults or packet loss.
- The dataset describes one controlled room with no HVAC operating during collection. Results are not evidence of operating-HVAC validation, physical fault diagnosis, cross-building generalisation or production readiness.
- Outputs are descriptive of this dataset and intervention design only.
