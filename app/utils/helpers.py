import pandas as pd
import numpy as np
from typing import List, Dict, Any

def preprocess_new_session(
    history: List[Dict[str, Any]],
    new_session: Dict[str, Any],
    model_features: List[str],
    perf_features: List[str]
) -> np.ndarray:
    """
    Appends the new session to the athlete's history and computes the exact
    expanding zscore and rolling 5-session features without leakage.
    Returns a numpy array of shape (1, len(model_features)) matching the order of model_features.
    """
    # 1. Reconstruct historical DataFrame
    df_rows = []
    for h in history:
        row = {
            "Start Date": pd.to_datetime(h["Start Date"]),
            **{feat: h[feat] for feat in perf_features}
        }
        df_rows.append(row)
        
    # Append new session
    new_row = {
        "Start Date": pd.to_datetime(new_session["Start Date"]),
        **{feat: new_session[feat] for feat in perf_features}
    }
    df_rows.append(new_row)
    
    df_player = pd.DataFrame(df_rows)
    df_player = df_player.sort_values("Start Date").reset_index(drop=True)
    
    # 2. Compute features using identical logic
    new_features = []
    for feat in perf_features:
        col_z = f'{feat}_zscore'
        # Expanding z-score using previous rows (excluding current via shift)
        m = df_player[feat].shift(1).expanding(min_periods=2).mean()
        s = df_player[feat].shift(1).expanding(min_periods=2).std()
        df_player[col_z] = (df_player[feat] - m) / (s + 1e-9)
        new_features.append(col_z)

        col_roll = f'{feat}_vs_roll5'
        # Rolling 5-session average using previous rows (excluding current via shift)
        roll_mean = df_player[feat].shift(1).rolling(5, min_periods=2).mean()
        df_player[col_roll] = (df_player[feat] - roll_mean) / (roll_mean.abs() + 1e-9)
        new_features.append(col_roll)

    # Fill NaNs with 0
    df_player[new_features] = df_player[new_features].fillna(0)
    
    # Extract the last row (corresponding to the new session)
    last_row = df_player.iloc[-1]
    
    # Select features in the exact order of model_features
    features_vec = []
    for col in model_features:
        features_vec.append(float(last_row[col]))
        
    return np.array([features_vec], dtype=np.float32)
