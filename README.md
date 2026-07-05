# Diabetes CGM Training Code and Dataset

This repository contains a small academic proof-of-concept for predicting blood glucose 30 minutes ahead from synthetic continuous glucose monitoring (CGM)-like data.

## Project Contents

- `diabetes_cgm_training_dataset.csv`: synthetic training dataset
- `train_glucose_prediction_model.py`: model training and evaluation script
- `training_sample_output.txt`: example console output from a successful run
- `README_diabetes_training_package.txt`: original package notes

## Dataset Summary

The dataset is synthetic and was created for demonstration and training purposes.

- 10 simulated patients
- 14 days of readings
- 5-minute sampling interval
- Contextual variables including:
  - `glucose_mg_dl`
  - `carbs_g`
  - `meal_flag`
  - `insulin_units`
  - `activity_min`
  - `heart_rate_bpm`
  - `stress_level_0_10`
  - `sleep_flag`
  - `target_glucose_30min`

## What the Script Does

The training script:

1. Loads the CSV dataset
2. Builds time-based and physiological features
3. Creates lag and rolling-window glucose features
4. Splits the data using a time-ordered 75/25 train-test split
5. Trains a `RandomForestRegressor`
6. Evaluates 30-minute-ahead glucose prediction performance
7. Converts predicted glucose values into simple risk labels:
   - `LOW` for glucose below 70 mg/dL
   - `NORMAL` for glucose between 70 and 180 mg/dL
   - `HIGH` for glucose above 180 mg/dL
8. Saves the trained model, prediction results, and plots

## Engineered Features

In addition to the original columns, the script generates:

- Time features: hour, minute, day of week
- Glucose lag features: 1, 2, 3, 6, and 12 previous readings
- Rolling glucose statistics over short windows
- Recent carb intake over 30 minutes
- Recent insulin and activity totals over 60 minutes

## Requirements

Install Python 3.9+ and the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

## How to Run

Keep the dataset and script in the same folder, then run:

```bash
python train_glucose_prediction_model.py
```

## Output Files

After a successful run, the script creates a `training_outputs/` folder containing:

- `glucose_prediction_random_forest_model.pkl`: saved trained model
- `glucose_prediction_test_results.csv`: test-set predictions and risk labels
- `forecast_trace.png`: actual vs predicted glucose trace over time
- `actual_vs_predicted.png`: scatter plot of actual vs predicted values

## Example Results

The included sample output reports:

- Rows after feature engineering: `40,140`
- Training rows: `30,105`
- Testing rows: `10,035`
- Number of features: `22`
- MAE: `9.21 mg/dL`
- RMSE: `12.06 mg/dL`
- MARD: `5.62%`
- Test risk classification accuracy: `0.94`

## Notes on Methodology

- The split is time-based instead of random, which is more appropriate for forecasting tasks.
- The model is intended as a simple baseline for a research workflow or supervisor demonstration.
- The real-time message printed by the script is an example decision-support output only.

## Important Disclaimer

This dataset is synthetic. It is not real patient data and must not be used for clinical care, diagnosis, treatment decisions, or any medical deployment.

This repository is for educational and academic proof-of-concept use only.

## Suggested Future Validation

For more realistic validation, consider testing the pipeline on a real diabetes dataset such as the OhioT1DM Dataset.
