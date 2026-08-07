# ── Add this as a new cell in your notebook, AFTER cell 161 (where rf_reg is trained) ──
# Retrains a DEPLOY-SAFE version of the RF Regressor:
# drops 'CaloriesPerActiveMins' because it's computed FROM Calories (the target),
# which is target leakage — that column won't be knowable at prediction time.
#
# Output goes to models/ at the repository root (was the notebook's own folder
# before the Smart-Device-Usage-Analysis reorganization) so app/utils.py can
# find it via MODELS_DIR without any manual file copying.

import joblib
import json
from pathlib import Path

# This cell is meant to be run from notebooks/03_ML_Phase/, two levels below
# the repo root -- adjust MODELS_DIR if you paste this into a notebook
# living somewhere else.
MODELS_DIR = Path.cwd().resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

features_deploy = [f for f in features_reg if f != 'CaloriesPerActiveMins']

rf_df_deploy = model_df[features_deploy + ['Calories']].dropna()
X_deploy = rf_df_deploy[features_deploy]
y_deploy = rf_df_deploy['Calories']

rf_reg_deploy = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf_reg_deploy.fit(X_deploy, y_deploy)

print(f"Deploy model trained on {len(features_deploy)} features, {len(X_deploy)} samples")

# Save the model
joblib.dump(rf_reg_deploy, MODELS_DIR / 'calories_rf_model.joblib')

# Save the feature list (order matters for prediction)
joblib.dump(features_deploy, MODELS_DIR / 'calories_rf_features.joblib')

# Save feature ranges/means so the app can set sensible input defaults
feature_stats = X_deploy.describe().T[['min', 'max', 'mean']].round(2)
feature_stats.to_json(MODELS_DIR / 'calories_rf_feature_stats.json', orient='index')

print("Saved: calories_rf_model.joblib, calories_rf_features.joblib, calories_rf_feature_stats.json")
print(f"Location: {MODELS_DIR}")
