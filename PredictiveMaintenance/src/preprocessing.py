"""
Data preparation shared by training and prediction.

The AI4I dataset uses one binary column per failure mode (TWF, HDF, PWF, OSF,
RNF) and a general "Machine failure" flag. The system needs a single label per
row (NORMAL or one failure mode), so build_target() turns those columns into one
integer class.
"""

import numpy as np
import pandas as pd

from src.core.events import FailureMode, SensorBundle

# Column order the models are trained on. Prediction must use the same order.
FEATURE_COLUMNS = [
    "type_enc",
    "air_temp",
    "process_temp",
    "rotational_speed",
    "torque",
    "tool_wear",
]

# Machine type L/M/H encoded as 0/1/2
TYPE_MAP = {"L": 0, "M": 1, "H": 2}

# Raw column names in the CSV.
RAW = {
    "type": "Type",
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}

# Flag the failure modes with prioritizing the order.

FLAG_TO_MODE = [
    ("TWF", FailureMode.TWF),
    ("HDF", FailureMode.HDF),
    ("PWF", FailureMode.PWF),
    ("OSF", FailureMode.OSF),
    ("RNF", FailureMode.RNF),
]


def load_dataset(path):
    return pd.read_csv(path)


def build_features(df):
    #Return a DataFrame with the model feature columns, in FEATURE_COLUMNS order.

    out = pd.DataFrame()
    out["type_enc"] = df[RAW["type"]].map(TYPE_MAP).fillna(0).astype(int)
    out["air_temp"] = df[RAW["air_temp"]]
    out["process_temp"] = df[RAW["process_temp"]]
    out["rotational_speed"] = df[RAW["rotational_speed"]]
    out["torque"] = df[RAW["torque"]]
    out["tool_wear"] = df[RAW["tool_wear"]]
    return out[FEATURE_COLUMNS]

#Turn the binary failure columns into a single int class per row.
def build_target(df):
    
    y = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        if int(df["Machine failure"].iloc[i]) == 0:
            y[i] = FailureMode.NORMAL.value
            continue
        chosen = FailureMode.NORMAL
        for flag, mode in FLAG_TO_MODE:
            if int(df[flag].iloc[i]) == 1:
                chosen = mode
                break
        # If "Machine failure" is 1 but no specific flag is set: treat as RNF.
        if chosen == FailureMode.NORMAL:
            chosen = FailureMode.RNF
        y[i] = chosen.value
    return y


# Turn one SensorBundle into a 2D array (1 row) for model.predict().
def bundle_to_features(bundle):
    row = {
        "type_enc": TYPE_MAP.get(bundle.machine_type, 0),
        "air_temp": bundle.air_temp,
        "process_temp": bundle.process_temp,
        "rotational_speed": bundle.rotational_speed,
        "torque": bundle.torque,
        "tool_wear": bundle.tool_wear,
    }
    return pd.DataFrame([[row[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

# Build a SensorBundle from a raw CSV row as a pandas Series.
def row_to_bundle(row):

    return SensorBundle(
        udi=int(row["UDI"]),
        product_id=str(row["Product ID"]),
        machine_type=str(row[RAW["type"]]),
        air_temp=float(row[RAW["air_temp"]]),
        process_temp=float(row[RAW["process_temp"]]),
        rotational_speed=float(row[RAW["rotational_speed"]]),
        torque=float(row[RAW["torque"]]),
        tool_wear=float(row[RAW["tool_wear"]]),
    )
