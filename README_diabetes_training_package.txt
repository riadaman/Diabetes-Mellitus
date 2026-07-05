Diabetes CGM Training Code and Dataset Package
==============================================

Research Title:
Intelligent Systems for Real-Time Monitoring and Control of Diabetes Mellitus

Files included:
1. diabetes_cgm_training_dataset.csv
   - Synthetic CGM-like dataset for academic proof-of-concept.
   - Contains 10 simulated patients and 14 days of 5-minute glucose readings.
   - Includes glucose, carbs, meal flag, insulin, activity, heart rate, stress, sleep, and 30-minute-ahead target.

2. train_glucose_prediction_model.py
   - Python training code.
   - Trains a Random Forest model for 30-minute ahead glucose prediction.
   - Saves model, predictions, and plots.

How to run:
1. Keep the CSV and Python file in the same folder.
2. Install required libraries:
   pip install pandas numpy scikit-learn matplotlib joblib
3. Run:
   python train_glucose_prediction_model.py

Important note:
The dataset is synthetic. It is made for demonstrating the research workflow to a supervisor.
It is not real patient data and must not be used for medical or clinical decision-making.

Suggested real dataset for future validation:
OhioT1DM Dataset, which contains CGM and contextual data from people with Type 1 diabetes.
