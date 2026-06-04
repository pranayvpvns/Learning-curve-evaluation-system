# preprocess.py
import numpy as np
import pandas as pd

# -------------------------------------------------------
# Configuration: Heuristic Behavioral Weights
# (Users can modify these if needed)
# -------------------------------------------------------
BEHAVIOR_WEIGHTS = {
    "hint": 0.1,
    "time_fast_threshold": 3,   # seconds threshold
    "time_penalty": 0.2,
    "confidence": 0.3,
    "scaffold": 0.1
}

def preprocess_data(df):
    print("\n✅ Running preprocess_data() with behavioral adjustment...")

    # Ensure required column exists
    df['correct'] = df['correct'].astype('int8')
    if 'opportunity' not in df.columns:
        df['opportunity'] = df.groupby(['studentId', 'skill']).cumcount() + 1
    # -------------------------------------------------------
    # Check availability of behavioral columns
    # -------------------------------------------------------
    behavioral_columns = [
        'hintCount',
        'timeTaken',
        'confidence(CONCENTRATING)',
        'confidence(CONFUSED)',
        'endsWithScaffolding'
    ]

    available_behavioral = [col for col in behavioral_columns if col in df.columns]

    if not available_behavioral:
        print("⚠ No behavioral columns found. Using correctness-based modeling.")
    else:
        print(f"ℹ Behavioral columns detected: {available_behavioral}")

    # -------------------------------------------------------
    # Heuristic Penalties
    # -------------------------------------------------------

    # Hint penalty
    df['hint_penalty'] = BEHAVIOR_WEIGHTS["hint"] * df.get('hintCount', 0)

    # Time penalty (fast attempts considered risky)
    df['time_penalty'] = np.where(
        df.get('timeTaken', BEHAVIOR_WEIGHTS["time_fast_threshold"]) 
        < BEHAVIOR_WEIGHTS["time_fast_threshold"],
        BEHAVIOR_WEIGHTS["time_penalty"],
        0.0
    )

    # Confidence penalty
    if 'confidence(CONCENTRATING)' in df.columns:
        df['confidence_penalty'] = (
            (1 - df['confidence(CONCENTRATING)']) 
            * BEHAVIOR_WEIGHTS["confidence"]
        )
    elif 'confidence(CONFUSED)' in df.columns:
        df['confidence_penalty'] = (
            df['confidence(CONFUSED)'] 
            * BEHAVIOR_WEIGHTS["confidence"]
        )
    else:
        df['confidence_penalty'] = 0.0

    # Scaffolding penalty
    df['scaffold_penalty'] = np.where(
        df.get('endsWithScaffolding', 0) == 1,
        BEHAVIOR_WEIGHTS["scaffold"],
        0.0
    )

    # -------------------------------------------------------
    # Combine penalties (heuristic weighting)
    # -------------------------------------------------------
    df['behavior_penalty'] = (
        df['hint_penalty'] +
        df['time_penalty'] +
        df['confidence_penalty'] +
        df['scaffold_penalty']
    )

    # Adjusted error
    df['adjusted_error'] = (1 - df['correct']) * (1 + df['behavior_penalty'])

    # Adjusted correctness (used for curves if needed)
    df['adjusted_correct'] = 1 - df['adjusted_error']

    print("✅ Added behavioral features: adjusted_error, adjusted_correct")
    print(df[['studentId', 'skill', 'correct', 'adjusted_correct']].head(5))

    return df