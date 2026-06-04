# adjusted_correctnes.py
import pandas as pd

def add_adjusted_error(df):
    """
    Compute behaviorally adjusted error (0–1).
    Uses hints, time, and confidence columns if available.
    """
    # Base error = 1 if wrong, 0 if correct
    df['base_error'] = 1 - df['correct']

    # Penalty components
    hint_penalty = 0.1 * df.get('hintCount', 0).fillna(0)
    time_penalty = 0.05 * (df.get('timeTaken', 0).fillna(0) / max(df.get('timeTaken', [1]).max(), 1))

    confidence_penalty = 0
    if 'confidence(CONFUSED)' in df.columns:
        confidence_penalty += 0.1 * df['confidence(CONFUSED)'].fillna(0)
    if 'confidence(FRUSTRATED)' in df.columns:
        confidence_penalty += 0.1 * df['confidence(FRUSTRATED)'].fillna(0)
    if 'confidence(CONCENTRATING)' in df.columns:
        confidence_penalty -= 0.05 * df['confidence(CONCENTRATING)'].fillna(0)

    # Adjusted error, bounded between 0 and 1
    df['adjusted_error'] = (df['base_error'] * (1 + hint_penalty + time_penalty + confidence_penalty)).clip(0, 1)
    print("\nSample of adjusted error calculations:")
    print(df[['correct', 'base_error', 'hintCount', 'timeTaken',
            'confidence(CONFUSED)', 'confidence(FRUSTRATED)',
            'confidence(CONCENTRATING)', 'adjusted_error']].head(10))

    return df
