# Dataset Card: UCI Room Occupancy Estimation

## Identity

- Repository: UCI Machine Learning Repository
- Dataset ID: 864
- DOI: 10.24432/C5P605
- License: CC BY 4.0
- Official page: https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
- Official CSV: https://archive.ics.uci.edu/static/public/864/data.csv

## Task

Four-class classification of manually observed room occupancy counts (0, 1, 2, 3) from multivariate environmental sensor readings.

## Recorded environment

A single 6m × 4.6m room with seven sensor nodes and one receiving/edge node arranged as a wireless star. No HVAC was operating during collection. Sensors measured temperature, illuminance, sound, CO2 and passive infrared motion. Measurements were transmitted about every 30 seconds, though the underlying sampling and aggregation procedures differed by sensor type.

## Schema and feature policy

The file contains 10,129 rows and 19 columns:

- `Date`, `Time`: timestamp fields used only to order observations.
- `S1_Temp`–`S4_Temp`: temperature in °C.
- `S1_Light`–`S4_Light`: illuminance in lux.
- `S1_Sound`–`S4_Sound`: sound-sensor amplifier output in volts.
- `S5_CO2`: CO2 concentration in ppm.
- `S5_CO2_Slope`: derived CO2 slope; excluded pending causal-alignment review.
- `S6_PIR`, `S7_PIR`: motion indicators.
- `Room_Occupancy_Count`: target, 0–3.

## Data caveats

- The repository reports 10,129 observations and no missing cells. The original methodology reports that incomplete vectors were removed before final modelling. The release is therefore not a complete raw packet-loss record.
- The original paper describes four days of data collection, while the distributed CSV spans seven distinct calendar dates with gaps. The project uses observed timestamps and does not assert seven continuous days.
- The UCI dataset page reports manual calibration for CO₂, sound and PIR sensors; the associated 2018 paper specifically mentions CO₂ and sound. Attribute the broader three-sensor statement to the UCI page.
- The room and occupancy range are controlled and narrow. Transfer to other buildings, layouts, seasons or HVAC conditions is not established.
- Ground truth was manually logged; timing errors around occupancy transitions are possible.
- Consecutive rows are temporally dependent.
- Occupancy labels do not identify sensor faults. All fault labels in this study are created by simulation.

## Intended use

A controlled educational/research benchmark for evaluating occupancy model robustness to explicitly defined synthetic sensor corruption.

## Out-of-scope use

The dataset is not a validated benchmark for real-world building-wide predictive maintenance, general anomaly detection or universal sensor drift detection.
