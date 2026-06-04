# plot_utils.py
import numpy as np
import pandas as pd

def prepare_chartjs_series(lc_skill, lc_agg, df, bkt_probs, pfa_probs, skill):
    """
    Prepares data for Chart.js visualization.
    Converts Pandas Series to JSON-serializable lists.
    """
    print("\n✅ Preparing Chart.js data...")

    # Convert all Pandas Series to lists
    chart_series = {
        "skill": skill,
        "skill_x": lc_skill['x'].tolist(),
        "skill_error": lc_skill['y_actual'].tolist(),
        "skill_smooth": lc_skill['y_pred'].tolist(),
        "skill_fit": lc_skill['y_pred'].tolist(),
        "agg_x": lc_agg['x'].tolist(),
        "agg_y": lc_agg['y_actual'].tolist(),
        "bkt_probs": bkt_probs.tolist() if hasattr(bkt_probs, "tolist") else list(bkt_probs),
        "pfa_probs": pfa_probs.tolist() if hasattr(pfa_probs, "tolist") else list(pfa_probs),
    }

    print("✅ Chart data prepared successfully.")
    return chart_series
