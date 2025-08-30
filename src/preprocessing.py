import pandas as pd
import numpy as np
from typing import List, Tuple
from src.utils import convert_sqft_to_m2


class Preprocessor:
    """
    Preprocessor para datos de casas con transformaciones:
    - Box-Cox para features sesgadas
    - Z-score para normalización
    - Min-max scaling para features escalables
    - One-hot encoding para variables categóricas
    """

    def __init__(self, boxcox_lambda: float = 0.3):
        self.boxcox_lambda = boxcox_lambda

        self.z_score_params = {}
        self.min_max_params = {}
        self.one_hot_params = {}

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

        # Features sesgadas: aplicar Box-Cox
        self.biased_features = [
            "precio",
            "metros_cubiertos",
            "edad",
            "area_m2",
            "tamanio_ambientes",
        ] + polynomial_features

        # Features normales: aplicar z-score
        self.normal_features = self.biased_features + ["ambientes"]

        # Features escalables: aplicar min-max scaling
        self.scalable_features = [
            "lat",
            "lon",
            "pisos",
        ]

    def fit_transform(
        self, df_train: pd.DataFrame, df_val: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        1. Fitea el training set (lo preprocesa y guarda los parámetros)
        2. Transforma el mismo preprocessing usanso los mismos parámetros
        """
        df_train_processed = self.fit(df_train)
        df_val_processed = self.transform(df_val)

        return df_train_processed, df_val_processed

    def fit(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """
        Transforma el training set y guarda los parámetros usados.
        """
        df_result = df_train.copy()

        # 1. Imputación de valores faltantes en pisos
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

    def transform(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica preprocessing usando parámetros ajustados al training set.
        """
        df_result = df_new.copy()

        # 1. Imputación en 'pisos' usando misma estrategia
        if "pisos" in df_result.columns:
            df_result["pisos"] = df_result["pisos"].fillna(1)

        # 2. One-hot encoding usando categorías del entrenamiento
        if "tipo" in df_result.columns:
            df_result = self._transform_one_hot_encoding(df_result, "tipo")

        # 3. Box-Cox transform
        self._apply_boxcox_transform(df_result, self.biased_features)

        # 4. Z-score usando parámetros guardados
        self._transform_z_score(df_result, self.normal_features)

        # 5. Min-max usando parámetros guardados
        self._transform_min_max_scale(df_result, self.scalable_features)

        return df_result

    def inverse_transform(self, data: np.ndarray, feature_name: str) -> np.ndarray:
        """
        Revierte transformaciones para una feature específica.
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
    def _fit_one_hot_encoding(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        Ajusta y aplica one-hot encoding guardando categorías.
        """
        # Guardar categorías únicas del entrenamiento
        categories = df[column].unique()
        self.one_hot_params[column] = categories

        dummies = pd.get_dummies(df[column], prefix=column, dtype=int)
        df_result = pd.concat([df, dummies], axis=1)

        return df_result.drop(column, axis=1)  # Eliminar columna original

    def _transform_one_hot_encoding(
        self, df: pd.DataFrame, column: str
    ) -> pd.DataFrame:
        """
        Aplica one-hot encoding usando categorías guardadas.
        """
        dummies = pd.get_dummies(df[column], prefix=column, dtype=int)

        # Usar solo categorías vistas en entrenamiento
        expected_cols = [f"{column}_{cat}" for cat in self.one_hot_params[column]]
        dummies = dummies.reindex(
            columns=expected_cols, fill_value=0
        )  # si hay alguna columna no presente en val, la llena de ceros

        df_result = pd.concat([df, dummies], axis=1)

        return df_result.drop(column, axis=1)  # Eliminar columna original

    ## Box-cox:
    def _apply_boxcox_transform(self, df: pd.DataFrame, features: List[str]) -> None:
        """
        Aplica transformación Box-Cox: y = (x^\lambda - 1)/\lambda o y = ln(x) si \lambda=0
        """
        for feature in features:
            if feature in df.columns:
                if self.boxcox_lambda == 0:
                    df[feature] = np.log(df[feature])  # Transformación logarítmica
                else:
                    # Box-Cox: y = (x^λ - 1)/λ
                    df[feature] = (
                        df[feature] ** self.boxcox_lambda - 1
                    ) / self.boxcox_lambda

    ## Z-score:
    def _fit_z_score_transform(self, df: pd.DataFrame, features: List[str]) -> None:
        """
        Ajusta y aplica normalización Z-score: z = (x - \mu)/\sigma
        """
        for feature in features:
            if feature in df.columns:
                mean = df[feature].mean()
                std = df[feature].std()

                # Guardar parámetros para transform e inverse_transform
                self.z_score_params[feature] = {"mean": mean, "std": std}
                df[feature] = (df[feature] - mean) / std

    def _transform_z_score(self, df: pd.DataFrame, features: List[str]) -> None:
        """
        Aplica Z-score usando parámetros guardados
        """
        for feature in features:
            if feature in df.columns and feature in self.z_score_params:
                params = self.z_score_params[feature]
                df[feature] = (df[feature] - params["mean"]) / params["std"]

    # Min/max scale
    def _fit_min_max_scale(self, df: pd.DataFrame, features: List[str]) -> None:
        """
        Ajusta y aplica min-max scaling: x' = (x - min)/(max - min)
        """
        for feature in features:
            if feature in df.columns:
                min_val = df[feature].min()
                max_val = df[feature].max()

                # Guardar parámetros min/max para transform
                self.min_max_params[feature] = {"min": min_val, "max": max_val}
                df[feature] = (df[feature] - min_val) / (max_val - min_val)

    def _transform_min_max_scale(self, df: pd.DataFrame, features: List[str]) -> None:
        """
        Aplica min-max scaling usando parámetros guardados.
        """
        for feature in features:
            if feature in df.columns and feature in self.min_max_params:
                params = self.min_max_params[feature]
                df[feature] = (df[feature] - params["min"]) / (
                    params["max"] - params["min"]
                )


def basic_data_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza básica del dataset. Convierte la columna "pileta" a int, y unifica columnas
    "Area" y "unidades" en "area_m2".
    """
    df_result = df.copy()

    # Convertimos la columna pileta a int
    df_result["pileta"] = df_result["pileta"].astype(int)

    # Convertimos 'Área' a m2, dentro de "area_m2"
    df_result["area_m2"] = df_result.apply(
        lambda row: convert_sqft_to_m2(row["Área"], row["unidades"]), axis=1
    )

    # Eliminar columnas ya procesadas
    df_result.drop(columns=["Área", "unidades"], inplace=True)

    return df_result


def add_column_status(
    df: pd.DataFrame, column_name: str, can_be_zero: bool = True
) -> None:
    """
    Crea crea una nueva columna indicando el estado del dato para la columna especificada.
    El dato puede estar:
    - 'presente': si el dato es mayor que cero
    - 'cero': si el dato es cero y el dato no puede ser cero
    - 'ausente': si el dato es nulo (NaN)
    """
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


def drop_conflicting_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina las columnas con datos faltantes en "edad" y "precio
    """
    df_result = df.copy()

    # Eliminar filas con valores críticos faltantes
    df_result.dropna(subset=["edad", "precio"], inplace=True)

    # Eliminar filas con precios inválidos
    df_result = df_result[df_result["precio"] > 0]

    return df_result
