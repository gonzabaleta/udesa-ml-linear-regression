import numpy as np
from src.models import RegresionLineal
from src.preprocessing import Preprocessor


def train_val_split(df, val_size, random_state=41):
    """
    Divide un dataframe en conjuntos de entrenamiento y validación.
    Hace una división aleatoria por filas.
    """
    train = df.sample(frac=1 - val_size, random_state=random_state)
    val = df.drop(train.index)
    return train, val


# Funciones para cross-validation:
def create_folds(df, k, random_state=42):
    np.random.seed(random_state)
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)  # randomizamos los indices

    folds = []
    fold_size = n // k  # tamaño del validation set

    for i in range(k):
        start_idx = i * fold_size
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


def cross_validate_model(X, lambdas, k, reg_mode):
    mse_scores = []  # MSE promedio para cada lambda

    for lambda_ in lambdas:
        fold_mse_scores = []  # MSE para cada fold

        folds = create_folds(X, k)

        for fold in folds:
            df_train, df_val = fold

            preprocessor = Preprocessor()
            df_train_proc, df_val_proc = preprocessor.fit_transform(df_train, df_val)
            X_train = df_train_proc.drop("precio", axis=1)
            X_val = df_val_proc.drop("precio", axis=1)
            y_train = df_train_proc["precio"]
            y_val = df_val_proc["precio"]

            model = (
                RegresionLineal(X_train, y_train, l1_reg=lambda_)
                if reg_mode == "l1"
                else RegresionLineal(X_train, y_train, l2_reg=lambda_)
            )

            model.train_gradient_descent(show_convergence=False)

            y_pred = model.predict(X_val)
            mse = model.mse(y_pred, y_val)
            fold_mse_scores.append(mse)

        mse_scores.append(np.mean(fold_mse_scores))

    return mse_scores


def create_model_datasets(df_train, df_val, features, target):
    return df_train[features], df_train[target], df_val[features], df_val[target]
