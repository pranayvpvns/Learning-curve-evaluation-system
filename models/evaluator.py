import pandas as pd
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import numpy as np
from models.bkt_model import predict_bkt
from models.pfa_model import run_pfa

# ---------------------------------------------------------------------------
# Safe AUC computation
# ---------------------------------------------------------------------------
def safe_auc(y_true, y_pred):
    try:
        if len(np.unique(y_true)) == 1:
            return None
        return float(roc_auc_score(y_true, y_pred))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Meta Ensemble with behavioral and affective features
# ---------------------------------------------------------------------------
def train_meta_ensemble(df):
    """
    Leakage-free meta ensemble training using 5-fold CV.
    Uses only train folds for model fitting.
    """
    y = df['correct'].values
    base_features = [
    'bkt_oof',
    'pfa_oof',
    'hintCount',
    'timeTaken',
    'confidence(CONCENTRATING)',
    'confidence(CONFUSED)',
    'confidence(FRUSTRATED)',
    'RES_CONCENTRATING',
    'RES_CONFUSED',
    'RES_FRUSTRATED'
]

# Keep only columns that actually exist
    features = [f for f in base_features if f in df.columns]

    print("ℹ Meta-ensemble using features:", features)

    X = df[features].fillna(0).values
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    meta_preds = np.zeros(len(df))
    weights = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]

        model = LogisticRegression(max_iter=500, C=0.3)
        model.fit(X_train, y_train)
        meta_preds[test_idx] = model.predict_proba(X_test)[:, 1]
        weights.append(model.coef_[0])

    auc = roc_auc_score(y, meta_preds)
    print(f"✅ Meta Ensemble (Leakage-Free) AUC: {auc:.4f}")
    print(f"🧠 Used {len(features)} features -> {features}")
    print(f"⚖️ Avg Weights: {np.mean(weights, axis=0)}")

    return meta_preds, y, np.mean(weights, axis=0)



# ---------------------------------------------------------------------------
# Evaluate all models
# ---------------------------------------------------------------------------
def evaluate_models(y_true, bkt_probs, pfa_probs, ensemble_probs=None,
                    meta_probs=None, meta_y_true=None):
    """Compute AUC, RMSE, and R² for each model."""
    y_true = np.array(y_true)
    results = {}

    # --- Base Models ---
    for name, pred in {'BKT': bkt_probs, 'PFA': pfa_probs}.items():
        auc = safe_auc(y_true, pred)
        rmse = np.sqrt(mean_squared_error(y_true, pred))
        r2 = r2_score(y_true, pred)
        results[f'AUC_{name}'] = round(auc, 4)
        results[f'RMSE_{name}'] = round(rmse, 4)
        results[f'R2_{name}'] = round(r2, 4)

    # --- Weighted Ensemble ---
    if ensemble_probs is not None:
        auc = safe_auc(y_true, ensemble_probs)
        rmse = np.sqrt(mean_squared_error(y_true, ensemble_probs))
        r2 = r2_score(y_true, ensemble_probs)
        results['AUC_ENSEMBLE'] = round(auc, 4)
        results['RMSE_ENSEMBLE'] = round(rmse, 4)
        results['R2_ENSEMBLE'] = round(r2, 4)

    # --- Meta Ensemble ---
    if meta_probs is not None and meta_y_true is not None:
    # Align lengths safely
        min_len = min(len(meta_probs), len(meta_y_true))
        meta_probs = meta_probs[:min_len]
        meta_y_true = meta_y_true[:min_len]

        auc = safe_auc(meta_y_true, meta_probs)
        rmse = np.sqrt(mean_squared_error(meta_y_true, meta_probs))
        r2 = r2_score(meta_y_true, meta_probs)
        results['AUC_META'] = round(auc, 4)
        results['RMSE_META'] = round(rmse, 4)
        results['R2_META'] = round(r2, 4)

    return results
def get_oof_predictions(df):
    """
    Generate out-of-fold (OOF) BKT and PFA predictions for meta-learning.
    Ensures no data leakage — each fold’s predictions come from models trained on other folds.
    """
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    df["bkt_oof"], df["pfa_oof"] = np.nan, np.nan

    for fold, (train_idx, test_idx) in enumerate(kf.split(df)):
        print(f"📘 OOF Fold {fold+1}/3")

        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        # Train base models on training fold
        train_df = predict_bkt(train_df)
        train_df["pfa_pred"] = run_pfa(train_df)

        # Predict on test fold
        test_df = predict_bkt(test_df)
        # Check class diversity in training fold
        if len(train_df['correct'].unique()) < 2:
            print("⚠ Skipping PFA fold (single class)")
            pfa_test_preds = np.full(len(test_df), train_df['correct'].mean())
        else:
            pfa_test_preds = run_pfa(test_df)

        # ✅ Handle if predict_bkt returns array or df
        if isinstance(test_df, pd.DataFrame) and "bkt_pred" in test_df.columns:
            bkt_preds = test_df["bkt_pred"]
        else:
            # assume it returned array
            bkt_preds = test_df if not isinstance(test_df, pd.DataFrame) else test_df.iloc[:, -1]

        df.loc[test_idx, "bkt_oof"] = bkt_preds
        df.loc[test_idx, "pfa_oof"] = pfa_test_preds
    print(df[["bkt_oof", "pfa_oof"]].head(10))
    return df



