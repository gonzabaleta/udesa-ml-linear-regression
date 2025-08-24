import pandas as pd
import numpy as np


def preprocess_train_val(df_train, df_val):
    df_train = df_train.copy()
    df_val = df_val.copy()

    # 1. imputación de valores faltantes en pisos
    df_train["pisos"] = df_train["pisos"].fillna(1)
    df_val["pisos"] = df_val["pisos"].fillna(1)

    # 2. one-hot encoding de variables categóricas (tipo)
    df_train, df_val = one_hot_encode(df_train, df_val, "tipo")

    # 3. normalización de los datos
    biased_features = ["precio", "metros_cubiertos", "edad", "area_m2"]
    normal_features = biased_features + ["ambientes"]
    scalable_features = ["lat", "lon", "pisos"]

    ## Transformación box-cox a las features sesgadas
    box_cox_transform(df_train, df_val, 0.3, biased_features)

    ## Z-score para las features ~normales
    z_score_params = z_score_transform(df_train, df_val, normal_features)

    ## Min-max para ubicacion
    min_max_params = min_max_scale(df_train, df_val, scalable_features)

    return df_train, df_val, z_score_params, min_max_params


def one_hot_encode(df_train, df_val, column):
    categories = pd.concat([df_train[column], df_val[column]]).unique()
    column_names = [f"{column}_{category}" for category in categories]

    train_dummies = pd.get_dummies(df_train[column], prefix=column, dtype=int)
    val_dummies = pd.get_dummies(df_val[column], prefix=column, dtype=int)

    # Si alguna columna falta en train o en val (es decir, la categoría
    # no está presente en este set), la rellenamos con ceros
    for col in column_names:
        if col not in train_dummies.columns:
            train_dummies[col] = 0
        if col not in val_dummies.columns:
            val_dummies[col] = 0

    # reordenamos columnas
    train_dummies = train_dummies[column_names]
    val_dummies = val_dummies[column_names]

    # agregamos las nuevas columnas al df
    df_train_results = pd.concat([df_train, train_dummies], axis=1)
    df_val_results = pd.concat([df_val, val_dummies], axis=1)

    # eliminamos la columna original
    df_train_results = df_train_results.drop(columns=column)
    df_val_results = df_val_results.drop(columns=column)

    return df_train_results, df_val_results


def box_cox_transform(df_train, df_val, lambda_, features):
    def apply_box_cox(df):
        if lambda_ == 0:
            return np.log(df)
        else:
            return (df**lambda_ - 1) / lambda_

    for feature in features:
        df_train[feature] = apply_box_cox(df_train[feature])
        df_val[feature] = apply_box_cox(df_val[feature])


def z_score_transform(df_train, df_val, features):
    def apply_z_score(df, mean_, std_):
        return (df - mean_) / std_

    # guardamos los parámetros para devolverlos en process_train_val
    # (después los vamos a necesitar)
    scaling_params = {}

    for feature in features:
        mean = df_train[feature].mean()
        std = df_train[feature].std()

        scaling_params[feature] = {"mean": mean, "std": std}

        df_train[feature] = apply_z_score(df_train[feature], mean, std)
        df_val[feature] = apply_z_score(df_val[feature], mean, std)

    return scaling_params


def min_max_scale(df_train, df_val, features):
    def apply_min_max(df, min_, max_):
        return (df - min_) / (max_ - min_)

    scaling_params = {}

    for feature in features:
        min_ = df_train[feature].min()
        max_ = df_train[feature].max()

        scaling_params[feature] = {"min": min_, "max": max_}

        df_train[feature] = apply_min_max(df_train[feature], min_, max_)
        df_val[feature] = apply_min_max(df_val[feature], min_, max_)

    return scaling_params


def add_column_status(df, column_name, can_be_zero=True):
    status_col_name = f"{column_name}_status"

    def get_status(value):
        if value > 0:
            return "presente"
        elif value == 0 and not can_be_zero:
            return "cero"
        else:
            return "ausente"

    status = df[column_name].apply(get_status)
    df[status_col_name] = status
