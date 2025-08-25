import pandas as pd
import numpy as np


class RegresionLineal:

    def __init__(self, X, y):
        # Chequeamos que X e y sean df o Series (para poder imprimir los nombres de las features)
        if not isinstance(X, pd.DataFrame) and not isinstance(X, pd.Series):
            raise TypeError("X must be a DataFrame or a Series")

        if not isinstance(y, pd.Series):
            raise TypeError("y must be a Series")

        self.feature_names = (
            ["intercept"] + list(X.columns)
            if isinstance(X, pd.DataFrame)
            else ["intercept"] + [X.name]
        )
        self.target_name = y.name

        # convertimos los df a numpy
        X_np = X.values
        y_np = y.values

        # agregamos una columna de unos a X como primera columna de X para el bias (intercept)
        ones = np.ones((X_np.shape[0], 1))
        self.X = np.column_stack((ones, X_np))
        self.y = y_np
        self.n_samples = len(self.y)

        self.coef = None

    def train_pinv(self):
        self.coef = np.linalg.pinv(self.X) @ self.y
        return self.__mse()

    def train_gradient_descent(
        self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6
    ):
        self.coef = np.zeros(self.X.shape[1])

        for i in range(max_iterations):
            y_pred = self.__predict()
            error = y_pred - self.y

            gradient = (1 / self.n_samples) * self.X.T @ error
            self.coef = self.coef - learning_rate * gradient

            # Convergencia: norma del gradiente cercana a cero
            if np.linalg.norm(gradient) < tolerance:
                print(f"Converged at iteration {i}")
                break

        return self.__mse()

    def mse(self, y_pred):
        """
        Método para calcular el MSE de nuevas predicciones
        """
        error = y_pred - self.y
        return (1 / (2 * self.n_samples)) * np.sum(error**2)

    def predict(self, X):
        if hasattr(X, "values"):  # Si es Series/DataFrame
            X = X.values

        # Asegurar que sea 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)  # Convertir de (n,) a (n, 1)

        # agregamos un 1 por el bias
        X = np.hstack((np.ones((X.shape[0], 1)), X))
        return X @ self.coef

    def print_coef(self):
        if self.coef is None:
            print(
                "Model not trained yet. Please run train_pinv() or train_gradient_descent()"
            )

        max_feature_length = max(len(feat) for feat in self.feature_names)

        for feature, coef in zip(self.feature_names, self.coef):
            print(f"{feature:<{max_feature_length}} {coef:>12.4f}")

    def __predict(self):
        """
        Método para predecir el training set
        """
        y_pred = self.X @ self.coef
        return y_pred

    def __mse(self):
        """
        Método para calcular el error MSE dentro del training set
        """
        y_pred = self.__predict()
        error = y_pred - self.y
        return (1 / (2 * self.n_samples)) * np.sum(error**2)
