# Project Architecture

```mermaid
flowchart TD
    A[Official UCI CSV] --> B[Schema validation and data audit]
    B --> C[15 measured sensor channels]
    B --> D[Date and time index only]
    C --> E[Whole-calendar-day split]
    D --> E
    E --> F[Training dates]
    E --> G[Validation date]
    E --> H[Later chronological holdout]
    F --> I[Fit baseline and augmentation models]
    G --> J[Clean validation metrics]
    H --> K[Clean test metrics]
    H --> L[Seeded missingness, burst and drift interventions with realized-change diagnostics]
    I --> J
    I --> K
    I --> M[Evaluate all models on same held-out inputs]
    L --> M
    J --> N[Metrics, manifest and figures]
    K --> N
    M --> N
    N --> O[Research report]
```

## Trust boundaries and controls

- Raw UCI data is a read-only input and is not committed to the repository.
- The target is separated from sensor predictors at load time.
- Date and time fields are not passed to the classifiers.
- The derived CO2 slope is excluded pending a causal-alignment audit.
- Whole calendar days are assigned to only one partition.
- Model preprocessing is fitted on training data only through scikit-learn pipelines.
- Stress interventions are applied to held-out sensor inputs while the target labels remain unchanged for paired comparisons.
- Every scenario has explicit random seeds and is recorded in the run manifest and metrics output.
- Outputs are descriptive of this dataset and intervention design only.
