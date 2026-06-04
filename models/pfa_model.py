# models/pfa_model.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer

def _feature_engineer(df):
    # Copy so we don't mutate upstream
    df = df.copy()

    # Ensure opportunity exists
    if 'opportunity' not in df.columns:
        df['opportunity'] = df.groupby(['studentId','skill']).cumcount() + 1

    # Prior successes & failures per student-skill
    df['prior_successes'] = df.groupby(['studentId','skill'])['correct'].cumcount().shift(fill_value=0)
    # compute cumulative successes up to previous attempt
    df['cum_success'] = df.groupby(['studentId','skill'])['correct'].cumsum() - df['correct']
    df['prior_successes'] = df['cum_success'].clip(lower=0)
    df['prior_failures'] = df['prior_successes'].rank(method='first') # placeholder
    # More robust prior failures:
    df['prior_attempts'] = df.groupby(['studentId','skill']).cumcount()
    df['prior_failures'] = (df.groupby(['studentId','skill'])['correct'].cumsum() - df['correct'])
    df['prior_failures'] = df['prior_attempts'] - df['prior_successes']
    df['prior_success_rate'] = df['prior_successes'] / (df['prior_attempts'].replace(0, np.nan))
    df['prior_success_rate'].fillna(0.0, inplace=True)

    # recent success rate (last 3 attempts) per student-skill
    df['recent_success_rate'] = df.groupby(['studentId','skill'])['correct'].rolling(3, min_periods=1).mean().reset_index(level=[0,1], drop=True).shift(fill_value=0)

    # hint, time, confidence features - safe defaults if missing
    df['hintCount'] = df.get('hintCount', 0).fillna(0)
    df['timeTaken'] = df.get('timeTaken', 0).fillna(0)
    df['log_time'] = np.log1p(df['timeTaken'])

    # target encode problemId as difficulty estimate
    if 'problemId' in df.columns:
        # global mean by problem
        prob_mean = df.groupby('problemId')['correct'].mean()
        df['problem_difficulty'] = df['problemId'].map(prob_mean).fillna(df['correct'].mean())
    else:
        df['problem_difficulty'] = 0.5

    # confidence columns: fill zeros if not present
    for c in ['confidence(CONFUSED)','confidence(FRUSTRATED)','confidence(CONCENTRATING)']:
        if c in df.columns:
            df[c] = df[c].fillna(0)
        else:
            df[c] = 0

    # skill one-hot (or label)
    df['skill_cat'] = df['skill'].astype('category').cat.codes

    # select model features
    features = [
        'prior_successes', 'prior_failures', 'prior_success_rate', 'recent_success_rate',
        'hintCount', 'timeTaken', 'log_time', 'problem_difficulty',
        'confidence(CONFUSED)', 'confidence(FRUSTRATED)', 'confidence(CONCENTRATING)',
        'skill_cat'
    ]
    # ensure features exist
    for f in features:
        if f not in df.columns:
            df[f] = 0

    return df, features

def run_pfa(df):
    """
    Improved PFA-like model using logistic regression with grouped CV.
    Returns OOF probabilities aligned with df.index.
    """

    df_proc, features = _feature_engineer(df)
    X = df_proc[features].values
    y = df_proc['correct'].values
    groups = df_proc['studentId'].values

    oof = np.zeros(len(df_proc), dtype=float)
    gkf = GroupKFold(n_splits=2)

    fold = 0
    for train_idx, test_idx in gkf.split(X, y, groups):
        fold += 1
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(
                C=1.0,
                solver='saga',
                penalty='l2',
                max_iter=1000
            ))
        ])

        # Handle single-class fold safely
        if len(np.unique(y_train)) < 2:
            print(f"⚠ Fold {fold}: single class detected. Using mean fallback.")
            proba = np.full(len(X_test), y_train.mean())
        else:
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]

        oof[test_idx] = proba

        try:
            auc = roc_auc_score(y_test, proba)
            print(f"[PFA] fold {fold} AUC = {auc:.4f}")
        except Exception:
            pass

    return oof