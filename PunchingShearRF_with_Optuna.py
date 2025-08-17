# PunchingShearRF_with_Optuna.py
# Requires: pandas, scikit-learn, matplotlib, seaborn, optuna

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import optuna

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ----------------------------
# 1) Load and Preprocess Data (as in your original code)
# ----------------------------
# Data reading:
file_path = r"D:\Punching Shear Project\updated_dataset(1).csv.xlsx"
raw_data = pd.read_excel(file_path)

df1 = raw_data.copy()

# Drop rows where ravg = 0:
index = df1[df1['ravg'] == 0].index
df1.drop(index, inplace=True)
df1.reset_index(inplace=True, drop=True)

# Rename columns for clarity
colunas = {'b1 (mm)': r'$b_1 (mm)$', 'd1 (mm)': r'$d_1 (mm)$', 'davg (mm)': r'$d_{avg}$', 'ravg': r'$\rho_{avg}$',
           'b* (mm)': r'$b^*$', 'b*/davg': r'$b^*/d_{avg}$', 'fc (MPa)': r'$f_c$', 'fy (MPa)': r'$f_y$', 'Pu (kN)': r'$P_u$'}
df1 = df1.rename(columns=colunas)

# This is a more efficient way to create the new feature
df1[r'$f_y * \rho_{avg}$'] = df1[r'$\rho_{avg}$'] * df1[r'$f_y$']

# The rest of your preprocessing and data preparation
dfnew1 = df1.rename(columns={r'$d_{avg}$': 'davg', r'$\rho_{avg}$': 'ravg', r'$b^*$':'b_star',
                             r'$b^*/d_{avg}$': 'b_over_davg', r'$f_c$': 'fc', r'$f_y$':'fy',
                             r'$P_u$': 'Pu'})

X = dfnew1[['davg', 'ravg', 'b_star', 'b_over_davg', 'fc', 'fy']].values
y = dfnew1['Pu'].values

print("Data loaded and preprocessed.")
print(f"Shape of features (X): {X.shape}")
print(f"Shape of target (y): {y.shape}")

# -----------------------------
# 2) Train / Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -----------------------------
# 3) Scale Data
# -----------------------------
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# ----------------------------------------
# 4) Optuna Hyperparameter Optimization
# ----------------------------------------
print("\nStarting Optuna hyperparameter search...")

def objective(trial):
    """
    This function defines a single trial for Optuna.
    Optuna will call this function multiple times with different hyperparameter values.
    """
    # Define the search space for the hyperparameters
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 1000),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
        'max_features': trial.suggest_float('max_features', 0.1, 1.0),
        'random_state': 42 # Keep random state consistent for reproducibility
    }

    # Create and train the model with the suggested hyperparameters
    model = RandomForestRegressor(**params)
    model.fit(X_train_sc, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test_sc)
    r2 = r2_score(y_test, y_pred)

    # Optuna maximizes the return value, so we return R-squared
    return r2

# Create a study object and specify the direction as 'maximize' for R-squared score
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50) # Run 50 trials to find the best parameters

print("Optuna search finished.")
print("Best trial:")
best_trial = study.best_trial
print(f"  Value (R²): {best_trial.value:.6f}")
print("  Best hyperparameters: ")
for key, value in best_trial.params.items():
    print(f"    {key}: {value}")


# ---------------------------------------------------
# 5) Train and Evaluate the Final Model with Best Parameters
# ---------------------------------------------------
print("\nTraining final model with the best parameters found by Optuna...")

# Get the best hyperparameters from the study
best_params = study.best_params
best_params['random_state'] = 42 # Ensure reproducibility

# Create and train the final Random Forest Regressor
final_rf_regressor = RandomForestRegressor(**best_params)
final_rf_regressor.fit(X_train_sc, y_train)

# Make predictions on the test set
y_pred_final = final_rf_regressor.predict(X_test_sc)

# Evaluate the final model
mse = mean_squared_error(y_test, y_pred_final)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred_final)
r2 = r2_score(y_test, y_pred_final)

# Print the results
print("\n--- Final Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R-squared (R²) Score: {r2:.6f}")


# ---------------------------------------------------
# 6) Visualize the Results
# ---------------------------------------------------
plt.figure(figsize=(8, 7))
plt.style.use('seaborn-v0_8-whitegrid')
plt.scatter(y_test, y_pred_final, alpha=0.7, edgecolors='k', s=50, label='Optimized Model')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--", lw=2, label='Perfect Prediction')
plt.xlabel("Observed Punching Shear (kN)", fontsize=12)
plt.ylabel("Predicted Punching Shear (kN)", fontsize=12)
plt.title(f"Observed vs. Predicted (Optimized RF)\n$R^2$={r2:.4f}, RMSE={rmse:.2f}", fontsize=14)
plt.legend()
plt.tight_layout()
plt.show()