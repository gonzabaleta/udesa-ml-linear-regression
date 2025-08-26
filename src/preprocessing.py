import pandas as pd
import numpy as np


class Preprocessor:

    def __init__(self, boxcox_lambda=0.3):
        self.boxcox_lambda = boxcox_lambda

        self.z_score_params = {}
        self.min_max_params = {}
        self.one_hot_params = (
            {}
        )  # acá guardamos las categorías vistas en train, para usar las mismas en val

        numerical_features = [
            "metros_cubiertos",
            "edad",
            "area_m2",
            "ambientes",
        ]

        # Agregamos las features del punto 4.2
        polynomial_features = []
        for feature in numerical_features:
            for i in range(2, 12):  # De _2 hasta _10
                polynomial_features.append(f"{feature}_{i}")

        self.biased_features = [
            "precio",
            "metros_cubiertos",
            "edad",
            "area_m2",
            "tamanio_ambientes",
        ] + polynomial_features
        self.normal_features = self.biased_features + ["ambientes"]
        self.scalable_features = ["lat", "lon", "pisos"]

    def fit_transform(self, df_train, df_val):
        df_train_processed = self.fit(df_train)
        df_val_processed = self.transform(df_val)

        return df_train_processed, df_val_processed

    def fit(self, df_train):
        """
        Preprocesa el training set y guarda los parámetros necesarios
        """
        df_result = df_train.copy()

        # 1. Imputación de valores faltantes en pisos (inputamos con un 1)
        if "pisos" in df_result.columns:
            df_result["pisos"] = df_result["pisos"].fillna(1)

        # 2. One-hot encoding de "tipo"
        if "tipo" in df_result.columns:
            df_result = self._fit_one_hot_encoding(df_result, "tipo")

        # 3. Box-Cox transform
        self._apply_boxcox_transform(df_result, self.biased_features)

        # 4. Z-score normalization
        self._fit_z_score_transform(df_result, self.normal_features)

        # 5. Min-max scaling
        self._fit_min_max_scale(df_result, self.scalable_features)

        return df_result

    def transform(self, df_new):
        """
        Preprocesa datos nuevos usando los parámetros guardados en fit()
        """
        df_result = df_new.copy()

        # 1. Imputación en 'pisos' igual que en el fiteo
        if "pisos" in df_result.columns:
            df_result["pisos"] = df_result["pisos"].fillna(1)

        # 2. One-hot encoding de 'tipo' (usando solo las categorías vistas en training)
        if "tipo" in df_result.columns:
            df_result = self._transform_one_hot_encoding(df_result, "tipo")

        # 3. Box-Cox transform
        self._apply_boxcox_transform(df_result, self.biased_features)

        # 4. Z-score (usando mean/std guardados en fiteo)
        self._transform_z_score(df_result, self.normal_features)

        # 5. Min-max (usar min/max guardados en fiteo)
        self._transform_min_max_scale(df_result, self.scalable_features)

        return df_result

    def inverse_transform(self, data, feature_name):
        """
        Revierte el preprocessing para una feature específica
        """
        result = data.copy()

        # 1. Invertir min-max scaling
        if feature_name in self.min_max_params:
            params = self.min_max_params[feature_name]
            result = result * (params["max"] - params["min"]) + params["min"]

        # 2. Invertir z-score
        if feature_name in self.z_score_params:
            params = self.z_score_params[feature_name]
            result = result * params["std"] + params["mean"]

        # 3. Invertir Box-Cox
        if feature_name in self.biased_features:
            if self.boxcox_lambda == 0:
                result = np.exp(result)
            else:
                result = (result * self.boxcox_lambda + 1) ** (1 / self.boxcox_lambda)

        return result

    # Métodos privados para cada transformación

    ## One-hot encoding:
    def _fit_one_hot_encoding(self, df, column):
        # guardamos las categorías vistas en train:
        categories = df[column].unique()
        self.one_hot_params[column] = categories

        # obtenemos un df solo con las nuevas columnas y lo concatenamos al original
        dummies = pd.get_dummies(df[column], prefix=column, dtype=int)
        df_result = pd.concat([df, dummies], axis=1)

        return df_result.drop(column, axis=1)  # eliminamos la columna original

    def _transform_one_hot_encoding(self, df, column):
        dummies = pd.get_dummies(df[column], prefix=column, dtype=int)

        # solo queremos las columnas vistas en training:
        # si alguna columna vista en training no está en val, la rellenamos con ceros
        expected_cols = [f"{column}_{cat}" for cat in self.one_hot_params[column]]
        dummies = dummies.reindex(columns=expected_cols, fill_value=0)

        df_result = pd.concat([df, dummies], axis=1)

        return df_result.drop(column, axis=1)  # eliminamos la columna original

    ## Box-cox:
    def _apply_boxcox_transform(self, df, features):
        """
        Aplica la transformación de Box-Cox con el lambda especificado en la inicialización
        Como el parámetro lambda es único (no depende del set en cuestión), necesitamos solo una función

        """
        for feature in features:
            if feature in df.columns:
                if self.boxcox_lambda == 0:
                    df[feature] = np.log(df[feature])
                else:
                    df[feature] = (
                        df[feature] ** self.boxcox_lambda - 1
                    ) / self.boxcox_lambda

    ## Z-score:
    def _fit_z_score_transform(self, df, features):
        for feature in features:
            if feature in df.columns:
                mean = df[feature].mean()
                std = df[feature].std()

                # por cada columna, guardamos la media y std calculadas
                # (las usaremos al momento de transformar nuevos datos o invertir
                # la transformación)
                self.z_score_params[feature] = {"mean": mean, "std": std}
                df[feature] = (df[feature] - mean) / std

    def _transform_z_score(self, df, features):
        """Z-score usando parámetros guardados"""
        for feature in features:
            if feature in df.columns and feature in self.z_score_params:
                params = self.z_score_params[feature]
                df[feature] = (df[feature] - params["mean"]) / params["std"]

    # Min/max scale
    def _fit_min_max_scale(self, df, features):
        """Min-max scaling guardando parámetros"""
        for feature in features:
            if feature in df.columns:
                min_val = df[feature].min()
                max_val = df[feature].max()

                # guardamos los parametros del minimo y máximo valor
                self.min_max_params[feature] = {"min": min_val, "max": max_val}
                df[feature] = (df[feature] - min_val) / (max_val - min_val)

    def _transform_min_max_scale(self, df, features):
        """Min-max scaling usando parámetros guardados"""
        for feature in features:
            if feature in df.columns and feature in self.min_max_params:
                params = self.min_max_params[feature]
                df[feature] = (df[feature] - params["min"]) / (
                    params["max"] - params["min"]
                )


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
