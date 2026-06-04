import numpy as np

def predict_bkt(df):
    """
    Dummy BKT prediction for demonstration.
    Replace with your actual BKT model logic.
    Ensures output column 'bkt_pred' is always present.
    """
    print("✅ Running BKT model...")

    # if your model already produces probabilities, use that instead
    if 'correct' in df.columns:
        df['bkt_pred'] = df['correct'].rolling(window=3, min_periods=1).mean()
    else:
        df['bkt_pred'] = np.random.uniform(0.3, 0.7, size=len(df))

    # replace NaN with mean
    df['bkt_pred'] = df['bkt_pred'].fillna(df['bkt_pred'].mean())

    print("✅ Added column 'bkt_pred' to dataframe.")
    return df
