import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 67


def load_phishing(folder="data/phishing"):
    train_df = pd.read_csv(os.path.join(folder, "train.csv"))
    test_df = pd.read_csv(os.path.join(folder, "test.csv"))
    return train_df, test_df


def load_bola(folder="data/bola"):
    train_df = pd.read_csv(os.path.join(folder, "train.csv"))
    test_df = pd.read_csv(os.path.join(folder, "test.csv"))
    return train_df, test_df


def separate_xy(df, id_col="id", target_col="target"):
    # Pertahankan indeks asli agar ID, fitur, dan target mengacu ke pemain/baris yang sama.
    ids = df[id_col].copy()
    drop_cols = [id_col]

    if target_col in df.columns:
        drop_cols.append(target_col)
        y = df[target_col].copy()
    else:
        y = None

    X = df.drop(columns=drop_cols)
    return ids, X, y


def split_data(X, y, val_ratio=0.2, classify=True, seed=SEED):
    stratify_by = y if classify else None
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=val_ratio, random_state=seed, stratify=stratify_by)

    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)

    return X_train, X_val, y_train, y_val
