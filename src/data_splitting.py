import numpy as np
import pandas as pd
from typing import Tuple, List
from src.models import RegresionLineal
from src.preprocessing import Preprocessor


def train_val_split(
    df: pd.DataFrame, val_size: float, random_state: int = 41
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Divide DataFrame en conjuntos de entrenamiento y validación, por filas,
    de manera aleatoria.
    """
    train = df.sample(frac=1 - val_size, random_state=random_state)
    val = df.drop(train.index)
    return train, val


# Funciones para cross-validation:
def create_folds(
    df: pd.DataFrame, k: int, random_state: int = 42
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Crea k folds para validación cruzada.

    - df : DataFrame a dividir en folds
    - k : Número de folds

    Devuelve:
    - Lista de (train_fold, val_fold) para cada fold
    """
    np.random.seed(random_state)
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)  # Mezcla aleatoria de índices

    folds = []
    fold_size = n // k  # Tamaño base de cada fold

    for i in range(k):
        start_idx = i * fold_size
        # el último fold toma las muestras restantes
        end_idx = start_idx + fold_size if i < k - 1 else n
        val_indices = indices[start_idx:end_idx]
        train_indices = np.concatenate([indices[:start_idx], indices[end_idx:]])

        folds.append(
            (
                df.iloc[train_indices],
                df.iloc[val_indices],
            )
        )

    return folds


def cross_validate_model(
    X: pd.DataFrame, lambdas: List[float], k: int, reg_mode: str
) -> List[float]:
    """
    Evalúa modelo para distintos lambdas de regularización, usando validación cruzada.

    X : DataFrame con features y target
    lambdas : Lista de parámetros de regularización a evaluar
    k : Número de folds para cross-validation
    reg_mode : Tipo de regularización: "l1" o "l2"

    Devuelve: MSE promedio para cada lambda
    """
    mse_scores = []  # MSE promedio para cada lambda

    for lambda_ in lambdas:
        fold_mse_scores = []  # MSE para cada fold

        folds = create_folds(X, k)

        for fold in folds:
            df_train, df_val = fold

            # Preprocessing independiente por fold
            preprocessor = Preprocessor()
            df_train_proc, df_val_proc = preprocessor.fit_transform(df_train, df_val)
            X_train = df_train_proc.drop("precio", axis=1)
            X_val = df_val_proc.drop("precio", axis=1)
            y_train = df_train_proc["precio"]
            y_val = df_val_proc["precio"]

            # entrenar modelo
            model = (
                RegresionLineal(X_train, y_train, l1_reg=lambda_)
                if reg_mode == "l1"
                else RegresionLineal(X_train, y_train, l2_reg=lambda_)
            )

            model.train_gradient_descent(show_convergence=False)

            # Evaluar en validation fold
            y_pred = model.predict(X_val)
            mse = model.mse(y_pred, y_val)
            fold_mse_scores.append(mse)

        mse_scores.append(np.mean(fold_mse_scores))

    return mse_scores


def create_model_datasets(
    df_train: pd.DataFrame, df_val: pd.DataFrame, features: List[str], target: str
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Dados datasets de training y validaiton, extrae las features y el target por separado
    """
    return df_train[features], df_train[target], df_val[features], df_val[target]
