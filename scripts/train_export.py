import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

def main():
    data_path = os.path.join("app", "data", "players.xlsx")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    # Load raw data
    print(f"Loading data from {data_path}...")
    df_raw = pd.read_excel(data_path)
    
    # 5.1 Filter Segment Name
    df = df_raw[df_raw['Segment Name'] == 'Whole Session'].copy()
    print(f"Rows after filtering Whole Session: {len(df)}")

    # 5.2 Numeric columns
    META_COLS = ['Athlete ID', 'Athlete Position', 'Athlete Groups',
                 'Start Date', 'Week Start Date', 'Month Start Date', 'Segment Name']
    num_cols = [c for c in df.columns if c not in META_COLS and df[c].dtype in [np.float64, np.int64]]

    # 5.3 Remove columns with >80% nulos
    null_pct = df[num_cols].isnull().mean()
    drop_cols = null_pct[null_pct > 0.80].index.tolist()
    num_cols = [c for c in num_cols if c not in drop_cols]
    df = df.drop(columns=drop_cols)
    print(f"Columns dropped (>80% nulls): {drop_cols}")

    # 5.4 Imputation by athlete median (<20% nulls)
    low_null = null_pct[(null_pct > 0) & (null_pct <= 0.20)].index.tolist()
    low_null = [c for c in low_null if c in num_cols]
    for col in low_null:
        df[col] = df.groupby('Athlete ID')[col].transform(lambda x: x.fillna(x.median()))
        df[col] = df[col].fillna(df[col].median())  # fallback global

    # 5.5 KNN Imputer (20-80% nulls)
    mid_null = null_pct[(null_pct > 0.20) & (null_pct <= 0.80)].index.tolist()
    mid_null = [c for c in mid_null if c in num_cols]
    if mid_null:
        imputer = KNNImputer(n_neighbors=5)
        df[mid_null] = imputer.fit_transform(df[mid_null])

    # Convert Start Date to datetime
    df['Start Date'] = pd.to_datetime(df['Start Date'])
    df = df.sort_values(['Athlete ID', 'Start Date']).copy()

    # 6. Feature Engineering
    PERF_FEATURES = [
        'Distance (m)', 'High Intensity Running (m)',
        'No. of High Intensity Events', 'Sprint Distance (m)',
        'No. of Sprints', 'Top Speed (kph)', 'Avg Speed (kph)',
        'Accelerations', 'Decelerations'
    ]
    PERF_FEATURES = [f for f in PERF_FEATURES if f in df.columns]

    new_features = []
    for feat in PERF_FEATURES:
        col_z = f'{feat}_zscore'
        def zscore_expanding(x):
            m = x.shift(1).expanding(min_periods=2).mean()
            s = x.shift(1).expanding(min_periods=2).std()
            return (x - m) / (s + 1e-9)
        df[col_z] = df.groupby('Athlete ID')[feat].transform(zscore_expanding)
        new_features.append(col_z)

        col_roll = f'{feat}_vs_roll5'
        roll_mean = df.groupby('Athlete ID')[feat].transform(
            lambda x: x.shift(1).rolling(5, min_periods=2).mean())
        df[col_roll] = (df[feat] - roll_mean) / (roll_mean.abs() + 1e-9)
        new_features.append(col_roll)

    df[new_features] = df[new_features].fillna(0)

    # 6.3 Remove redundancy (correlation > 0.95)
    all_candidate = PERF_FEATURES + new_features
    corr_matrix = df[all_candidate].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
    MODEL_FEATURES = [f for f in all_candidate if f not in to_drop]

    print(f"Selected MODEL_FEATURES ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
    print(f"Dropped features: {to_drop}")

    RANDOM_STATE = 42
    MIN_SESSIONS = 6
    TRAIN_RATIO = 0.70

    metadata = {
        "MODEL_FEATURES": MODEL_FEATURES,
        "PERF_FEATURES": PERF_FEATURES,
        "athletes": {}
    }

    athletes = df['Athlete ID'].unique()
    os.makedirs(os.path.join("app", "model", "models"), exist_ok=True)

    for athlete_id in athletes:
        player_df = df[df['Athlete ID'] == athlete_id].sort_values('Start Date').copy()
        n = len(player_df)
        
        # We need standard python types for JSON serialization
        ath_key = str(int(athlete_id))

        if n < MIN_SESSIONS:
            print(f"Skipping athlete {ath_key} due to insufficient sessions ({n} < {MIN_SESSIONS})")
            continue

        # Split train/test (temporal)
        cut = int(n * TRAIN_RATIO)
        train_df = player_df.iloc[:cut].copy()
        
        X_train = train_df[MODEL_FEATURES].values

        # Scaler
        scaler = RobustScaler()
        X_train_sc = scaler.fit_transform(X_train)

        # Adaptive contamination
        iso_pre = IsolationForest(n_estimators=100, contamination=0.10, random_state=RANDOM_STATE)
        iso_pre.fit(X_train_sc)
        pre_scores = iso_pre.decision_function(X_train_sc)
        adaptive_contamination = float(np.clip(
            np.mean(pre_scores < np.percentile(pre_scores, 10)), 0.01, 0.40))

        # Final model
        iso = IsolationForest(
            n_estimators=200,
            contamination=adaptive_contamination,
            max_features=1.0,
            bootstrap=True,
            random_state=RANDOM_STATE
        )
        iso.fit(X_train_sc)

        # Pipeline for ONNX
        pipeline = Pipeline([
            ('scaler', scaler),
            ('iso', iso)
        ])

        # Export pipeline to ONNX
        initial_type = [('float_input', FloatTensorType([None, len(MODEL_FEATURES)]))]
        onx = to_onnx(pipeline, initial_types=initial_type, target_opset={'': 13, 'ai.onnx.ml': 3})

        onnx_filename = f"{ath_key}.onnx"
        onnx_filepath = os.path.join("app", "model", "models", onnx_filename)
        with open(onnx_filepath, "wb") as f:
            f.write(onx.SerializeToString())

        # Median of performance features in the train set for direction checking
        train_median = train_df[PERF_FEATURES].median().to_dict()

        # Save athlete's history
        history_list = []
        for _, row in player_df.iterrows():
            session = {
                "Start Date": row["Start Date"].isoformat(),
            }
            for feat in PERF_FEATURES:
                # convert float to standard python float
                session[feat] = float(row[feat])
            history_list.append(session)

        metadata["athletes"][ath_key] = {
            "train_median": {feat: float(val) for feat, val in train_median.items()},
            "history": history_list,
            "contamination_usado": float(round(adaptive_contamination, 4))
        }
        print(f"Successfully trained & exported model for athlete {ath_key} (contamination: {adaptive_contamination:.4f})")

    # Save metadata JSON
    metadata_filepath = os.path.join("app", "model", "models", "metadata.json")
    with open(metadata_filepath, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved metadata for {len(metadata['athletes'])} athletes to {metadata_filepath}")
    print("Done!")

if __name__ == "__main__":
    main()
