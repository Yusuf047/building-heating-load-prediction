"""Data loading, models and evaluation for heating-load prediction."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

SEED = 42
TARGET = "heating_load"
NUMERIC = ["relative_compactness", "surface_area", "wall_area", "roof_area", "overall_height", "glazing_area"]
CATEGORICAL = ["orientation", "glazing_distribution"]
FEATURES = NUMERIC + CATEGORICAL

# Stage 1 changes the hidden layers only. Stage 2 keeps the winner and changes one setting at a time.
ARCHITECTURES = {"A1": [32], "A2": [100], "A3": [100, 50], "A4": [150, 75, 25], "A5": [64, 64]}
BASE = {"activation": "relu", "optimizer": "Adam", "learning_rate": 0.001, "dropout": 0.0}
TUNING = {
    "tanh activation": {"activation": "tanh"},
    "tanh + RMSprop": {"activation": "tanh", "optimizer": "RMSprop"},
    "tanh + learning rate 0.0005": {"activation": "tanh", "learning_rate": 0.0005},
    "tanh + dropout 0.1": {"activation": "tanh", "dropout": 0.1},
    "tanh + dropout 0.2": {"activation": "tanh", "dropout": 0.2},
}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.isna().any().any() or df.duplicated().any():
        raise ValueError("Expected complete, unique rows")
    return df


def shape_groups(df) -> pd.Series:
    """The 768 designs are variations on 12 building shapes; relative compactness identifies them."""
    return df["relative_compactness"].astype(str)


def random_split(df, seed=SEED):
    """56/14/30 train/validation/test. Validation picks the model; test is scored at the end."""
    dev, test = train_test_split(df, test_size=0.30, random_state=seed)
    train, val = train_test_split(dev, test_size=0.20, random_state=seed)
    return train, val, test


def preprocessor():
    return make_column_transformer(
        (MinMaxScaler(), NUMERIC),
        (OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL),
    )


def linear_model():
    return make_pipeline(preprocessor(), LinearRegression())


def forest_model(seed=SEED):
    return make_pipeline(preprocessor(), RandomForestRegressor(500, random_state=seed, n_jobs=-1))


def fit_mlp(train, val, layers, activation="relu", optimizer="Adam", learning_rate=0.001,
            dropout=0.0, epochs=500, patience=30, seed=SEED):
    """Train one network and return (predict function, history)."""
    import tensorflow as tf
    from tensorflow.keras import layers as kl

    tf.keras.utils.set_random_seed(seed)
    prep = preprocessor().fit(train[FEATURES])
    xtr, xva = prep.transform(train[FEATURES]), prep.transform(val[FEATURES])
    net = tf.keras.Sequential([kl.Input((xtr.shape[1],))])
    for units in layers:
        net.add(kl.Dense(units, activation=activation))
        if dropout:
            net.add(kl.Dropout(dropout))
    net.add(kl.Dense(1))
    opt = {"Adam": tf.keras.optimizers.Adam, "RMSprop": tf.keras.optimizers.RMSprop}[optimizer]
    net.compile(optimizer=opt(learning_rate), loss="mse")
    hist = net.fit(xtr, train[TARGET].to_numpy(), validation_data=(xva, val[TARGET].to_numpy()),
                   epochs=epochs, batch_size=32, verbose=0,
                   callbacks=[tf.keras.callbacks.EarlyStopping("val_loss", patience=patience,
                                                               restore_best_weights=True)])
    return (lambda d: net.predict(prep.transform(d[FEATURES]), verbose=0).ravel()), hist.history


def score(y, pred) -> dict:
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)), "R2": float(r2_score(y, pred))}


def grouped_folds(df, n_folds=6, seed=SEED):
    """Hold out whole building shapes: every fold tests two shapes never seen in training."""
    shapes = np.array(sorted(shape_groups(df).unique()))
    order = np.random.default_rng(seed).permutation(len(shapes))
    groups = shape_groups(df)
    for part in np.array_split(shapes[order], n_folds):
        mask = groups.isin(part)
        yield list(part), df[~mask], df[mask]
