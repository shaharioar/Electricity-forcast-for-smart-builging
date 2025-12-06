# enhanced_power_forecast.py
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import timedelta, datetime
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import joblib
import lightgbm as lgb

# Try to import xgboost (optional). If not installed, code will skip it.
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

FILE_PATH = "household_power_consumption.txt"
TARGET = "Global_active_power"
RANDOM_STATE = 42

def load_and_preprocess(file_path):
    """Load, parse datetimes and handle missing values more robustly."""
    print("Loading dataset...")
    df = pd.read_csv(file_path, sep=';', low_memory=False)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    df.set_index('DateTime', inplace=True)
    df.drop(columns=['Date', 'Time'], errors='ignore', inplace=True)

    # Replace '?' with NaN and convert to numeric
    for col in df.columns:
        df[col] = df[col].replace('?', np.nan)
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Interpolate linearly and then forward/backfill as fallback (better for time series)
    df = df.sort_index()
    df = df.interpolate(method='time', limit_direction='both')
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True)

    # Resample to daily mean (same as your original choice)
    df_daily = df.resample('D').mean()
    # At this point if any remaining NaNs exist, fill with column median
    if df_daily.isnull().sum().sum() > 0:
        df_daily.fillna(df_daily.median(), inplace=True)

    print(f"Loaded and resampled to daily frequency. Shape: {df_daily.shape}")
    return df_daily

def create_features(df, target=TARGET, max_lag=14):
    """Add calendar, lag and rolling features + cyclical transforms."""
    df = df.copy()
    # calendar features
    df['Day'] = df.index.day
    df['Month'] = df.index.month
    df['Year'] = df.index.year
    df['DayOfWeek'] = df.index.dayofweek
    df['DayOfYear'] = df.index.dayofyear
    df['WeekOfYear'] = df.index.isocalendar().week.astype(int)

    # cyclical encodings for day-of-year to capture yearly seasonality
    df['sin_doy'] = np.sin(2 * np.pi * df['DayOfYear'] / 365.25)
    df['cos_doy'] = np.cos(2 * np.pi * df['DayOfYear'] / 365.25)

    # lags
    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = df[target].shift(lag)

    # rolling statistics
    df['roll_mean_7'] = df[target].rolling(window=7, min_periods=1).mean().shift(1)
    df['roll_std_7'] = df[target].rolling(window=7, min_periods=1).std().shift(1).fillna(0)
    df['roll_mean_30'] = df[target].rolling(window=30, min_periods=1).mean().shift(1)

    # exponential weighted mean
    df['ewm_7'] = df[target].ewm(span=7, adjust=False).mean().shift(1)

    # drop rows with NaNs produced by shifting/lags
    df.dropna(inplace=True)

    print(f"Features created. New shape: {df.shape}")
    return df

def train_test_split_time_series(df, train_frac=0.8):
    cutoff = int(len(df) * train_frac)
    train = df.iloc[:cutoff].copy()
    test = df.iloc[cutoff:].copy()
    return train, test

def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    """Fit if not fitted and evaluate on test set, returning metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n{name} performance on test set:")
    print(f"  MSE: {mse:.6f}  RMSE: {rmse:.6f}  MAE: {mae:.6f}  R2: {r2:.6f}")
    return dict(name=name, model=model, mse=mse, rmse=rmse, mae=mae, r2=r2, y_pred=y_pred)

def randomized_search_time_series(estimator, param_dist, X, y, n_iter=25, cv_splits=5):
    tss = TimeSeriesSplit(n_splits=cv_splits)
    rs = RandomizedSearchCV(estimator=estimator, param_distributions=param_dist,
                            n_iter=n_iter, cv=tss, random_state=RANDOM_STATE,
                            scoring='neg_mean_squared_error', n_jobs=-1, verbose=0)
    rs.fit(X, y)
    return rs

def main():
    # Load & preproc
    df = load_and_preprocess(FILE_PATH)
    if df is None or df.empty:
        raise SystemExit("No data loaded.")

    df_feat = create_features(df, TARGET)

    # train/test split (time-ordered)
    train, test = train_test_split_time_series(df_feat, train_frac=0.8)
    features = [c for c in train.columns if c != TARGET]

    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")
    results = []

    # Simple pipelines for linear models (scale + linear model)
    linear_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", StandardScaler()),
        ("lr", LinearRegression())
    ])
    ridge_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(random_state=RANDOM_STATE))
    ])
    lasso_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", StandardScaler()),
        ("lasso", Lasso(random_state=RANDOM_STATE))
    ])

    # Tree-based models (no scaling required)
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE, max_iter=200)
    lgbm = lgb.LGBMRegressor(random_state=RANDOM_STATE, n_estimators=500, learning_rate=0.05, n_jobs=-1)
    xgb_model = None
    if HAS_XGB:
        xgb_model = xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, n_estimators=500, verbosity=0)

    # Evaluate baseline linear models
    results.append(evaluate_model("LinearRegression", linear_pipeline, X_train, y_train, X_test, y_test))
    results.append(evaluate_model("Ridge", ridge_pipeline, X_train, y_train, X_test, y_test))
    results.append(evaluate_model("Lasso", lasso_pipeline, X_train, y_train, X_test, y_test))

    # Hyperparameter search for RandomForest and LightGBM (randomized search with time series CV)
    print("\nHyperparameter search for RandomForest (RandomizedSearchCV)...")
    rf_param_dist = {
        "n_estimators": [100, 200, 400],
        "max_depth": [6, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }
    rf_rs = randomized_search_time_series(rf, rf_param_dist, X_train, y_train, n_iter=25, cv_splits=5)
    best_rf = rf_rs.best_estimator_
    print("Best RF params:", rf_rs.best_params_)
    results.append(evaluate_model("RandomForest (tuned)", best_rf, X_train, y_train, X_test, y_test))

    print("\nHyperparameter search for LightGBM (RandomizedSearchCV)...")
    lgb_param_dist = {
        "num_leaves": [31, 63, 127],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "n_estimators": [200, 500, 800],
        "min_child_samples": [5, 10, 20]
    }
    lgb_rs = randomized_search_time_series(lgbm, lgb_param_dist, X_train, y_train, n_iter=25, cv_splits=5)
    best_lgb = lgb_rs.best_estimator_
    print("Best LGB params:", lgb_rs.best_params_)
    results.append(evaluate_model("LightGBM (tuned)", best_lgb, X_train, y_train, X_test, y_test))

    # Optional XGBoost
    if HAS_XGB:
        results.append(evaluate_model("XGBoost", xgb_model, X_train, y_train, X_test, y_test))

    # HistGradientBoosting
    results.append(evaluate_model("HistGradientBoosting", hgb, X_train, y_train, X_test, y_test))

    # Take top 3 models by R2 for stacking
    results_sorted = sorted(results, key=lambda r: r['r2'], reverse=True)
    print("\nTop models by R2:")
    for r in results_sorted[:5]:
        print(f"  {r['name']}: R2={r['r2']:.6f}")

    top_models = []
    top_names = []
    for r in results_sorted[:3]:
        top_models.append(r['model'])
        top_names.append(r['name'])

    # Stacking ensemble
    print("\nTraining StackingRegressor with top models:", top_names)
    # Use a small meta-learner (Ridge) with scaling
    stacking = StackingRegressor(
        estimators=[(f"m{i}", mdl) for i, mdl in enumerate(top_models)],
        final_estimator=Ridge(),
        n_jobs=-1,
        passthrough=False
    )
    results.append(evaluate_model("StackingEnsemble", stacking, X_train, y_train, X_test, y_test))

    # Weighted average ensemble of top 3 predictions (weights proportional to R2)
    print("\nCreating weighted-average ensemble of top 3 models' predictions.")
    # Fit the top models on full training data
    for r in results_sorted[:3]:
        r['model'].fit(X_train, y_train)

    preds = np.column_stack([r['model'].predict(X_test) for r in results_sorted[:3]])
    # Derive weights from positive r2 scores, fallback to equal weights
    r2s = np.array([max(0.0, r['r2']) for r in results_sorted[:3]])
    if r2s.sum() == 0:
        weights = np.ones(len(r2s)) / len(r2s)
    else:
        weights = r2s / r2s.sum()
    ensemble_pred = preds.dot(weights)
    mse = mean_squared_error(y_test, ensemble_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, ensemble_pred)
    r2 = r2_score(y_test, ensemble_pred)
    print(f"Weighted Ensemble -> RMSE: {rmse:.6f}, MAE: {mae:.6f}, R2: {r2:.6f}")

    # Pick the best by R2 among all trained entries
    final_all = results + [dict(name='WeightedEnsemble', model=None, mse=mse, rmse=rmse, mae=mae, r2=r2)]
    best = max(final_all, key=lambda r: r['r2'])
    print(f"\nBest model overall: {best['name']} (R2 = {best['r2']:.6f})")

    # If stacking was best, save stacking, else save best model object
    model_to_save = None
    if best['name'] == 'StackingEnsemble':
        model_to_save = stacking
    elif best['name'] == 'WeightedEnsemble':
        # weighted ensemble uses multiple fitted models; store their names and weights
        model_metadata = {
            "components": [r['name'] for r in results_sorted[:3]],
            "weights": weights.tolist()
        }
        joblib.dump(model_metadata, "weighted_ensemble_meta.joblib")
        for i, r in enumerate(results_sorted[:3]):
            joblib.dump(r['model'], f"component_{i}_{r['name']}.joblib")
        print("Saved weighted ensemble metadata and component models.")
    else:
        model_to_save = best['model']

    if model_to_save is not None:
        joblib.dump(model_to_save, "best_model.joblib")
        print(f"Saved model to best_model.joblib ({best['name']}).")

    # Provide a simple forecasting function using the saved/best model
    def predict_for_date(model, date_obj, full_df, features_list):
        """Create required features for a single future date and predict."""
        # use last available target values for lags when predicting truly out-of-sample
        last_known = full_df[TARGET].iloc[-max(1, 14):]  # last up to 14 days
        # Build feature dict
        d = {}
        d['Day'] = date_obj.day
        d['Month'] = date_obj.month
        d['Year'] = date_obj.year
        d['DayOfWeek'] = date_obj.weekday()
        d['DayOfYear'] = date_obj.timetuple().tm_yday
        d['WeekOfYear'] = date_obj.isocalendar()[1]
        d['sin_doy'] = np.sin(2 * np.pi * d['DayOfYear'] / 365.25)
        d['cos_doy'] = np.cos(2 * np.pi * d['DayOfYear'] / 365.25)

        # fill lag_i with last known values where available
        for lag in [1,2,3,7,14]:
            if len(full_df) >= lag:
                d[f"lag_{lag}"] = full_df[TARGET].iloc[-lag]
            else:
                d[f"lag_{lag}"] = full_df[TARGET].mean()

        d['roll_mean_7'] = full_df[TARGET].rolling(window=7, min_periods=1).mean().iloc[-1]
        d['roll_std_7'] = full_df[TARGET].rolling(window=7, min_periods=1).std().iloc[-1] if len(full_df) >= 2 else 0.0
        d['roll_mean_30'] = full_df[TARGET].rolling(window=30, min_periods=1).mean().iloc[-1]
        d['ewm_7'] = full_df[TARGET].ewm(span=7, adjust=False).mean().iloc[-1]

        X_new = pd.DataFrame([d], columns=features_list)
        return float(model.predict(X_new)[0])

    # Example interactive prompt (non-blocking if needed)
    if model_to_save is not None:
        while True:
            try:
                s = input("\nEnter future date for forecast (DD/MM/YYYY) or 'exit': ")
                if s.strip().lower() == 'exit':
                    break
                dt = datetime.strptime(s.strip(), "%d/%m/%Y").date()
                pred = predict_for_date(model_to_save, dt, df_feat, features)
                print(f"Predicted avg Global_active_power for {s}: {pred:.6f} kW")
            except Exception as e:
                print("Error:", e)
    else:
        print("Best model is a weighted ensemble. You can load components and metadata to predict using the saved files.")

if __name__ == "__main__":
    main()
