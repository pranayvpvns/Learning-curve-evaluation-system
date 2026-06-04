import pandas as pd
import numpy as np


def add_adjusted_error(df):
    """
    Compute behaviorally adjusted error (0–1 scale).
    If behavioral columns are missing, falls back to correctness-based error.
    """

    # Base error = 1 if wrong, 0 if correct
    df['base_error'] = 1 - df['correct']

    # Check for behavioral columns
    behavioral_cols = [
        'hintCount',
        'timeTaken',
        'confidence(CONFUSED)',
        'confidence(FRUSTRATED)',
        'confidence(CONCENTRATING)'
    ]

    available = [col for col in behavioral_cols if col in df.columns]

    if not available:
        print("⚠ No behavioral columns found. Adjusted error equals raw error.")
        df['adjusted_error'] = df['base_error']
        return df

    print(f"ℹ Behavioral columns detected: {available}")

    # Safe defaults (no random generation)
    hint_penalty = 0.1 * df.get('hintCount', 0)
    if 'timeTaken' in df.columns:
        max_time = max(df['timeTaken'].max(), 1)
        time_penalty = 0.05 * (df['timeTaken'] / max_time)
    else:
        time_penalty = 0

        # Always initialize confidence_penalty
    confidence_penalty = 0

    if 'confidence(CONFUSED)' in df.columns:
        confidence_penalty += 0.1 * df['confidence(CONFUSED)']

    if 'confidence(FRUSTRATED)' in df.columns:
        confidence_penalty += 0.1 * df['confidence(FRUSTRATED)']

    if 'confidence(CONCENTRATING)' in df.columns:
        confidence_penalty -= 0.05 * df['confidence(CONCENTRATING)']

    # Adjusted error bounded between 0–1
    df['adjusted_error'] = (
        df['base_error'] * (1 + hint_penalty + time_penalty + confidence_penalty)
    ).clip(0, 1)

    print("\n🧾 Sample of adjusted error calculations:")
    print(df[
        ['studentId', 'skill', 'correct', 'base_error',
         'adjusted_error']
    ].head(5))

    return df


def compute_learning_curve_skill(df, skill):
    """
    Compute per-skill learning curve (error rate) and its smoothed version.
    Uses adjusted error if available.
    """
    print(f"\n✅ Running compute_learning_curve_skill() for skill: {skill}")

    sub = df[df['skill'] == skill]

    # Explicit metric selection
    if 'adjusted_error' in sub.columns:
        metric_col = 'adjusted_error'
        print("ℹ Using behavior-adjusted learning curve.")
    else:
        metric_col = 'correct'
        print("ℹ Using correctness-based learning curve.")

    # Convert correctness → error rate if needed
    sub['error_val'] = (
        1 - sub[metric_col] if metric_col == 'correct' else sub[metric_col]
    )

    # Compute average error per opportunity
    grouped = (
        sub.groupby('opportunity')['error_val']
        .mean()
        .reset_index()
        .rename(columns={'opportunity': 'x', 'error_val': 'y_actual'})
    )

    # Add rolling mean smoothing
    grouped['y_pred'] = grouped['y_actual'].rolling(window=3, min_periods=1).mean()

    print(f"✅ Smoothed learning curve for skill '{skill}' created ({len(grouped)} points)")
    return grouped


def compute_learning_curve_agg(df):
    """
    Compute aggregated learning curves across all students and skills.
    """
    print("\n✅ Running compute_learning_curve_agg()...")

    if 'adjusted_error' not in df.columns:
        print("ℹ No adjusted error found. Using raw correctness for aggregation.")
        df['adjusted_error'] = 1 - df['correct']

    grouped = (
        df.groupby(['studentId', 'opportunity'])['adjusted_error']
        .mean()
        .reset_index()
        .rename(columns={'opportunity': 'x', 'adjusted_error': 'y_actual'})
    )

    print(f"✅ Aggregated learning curves ready. Shape: {grouped.shape}")
    return grouped