import pandas as pd
import numpy as np


class RegresionLineal:

    def __init__(self, X, y, l1_reg=0, l2_reg=0):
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

        # parametros de regularización
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg

        self.coef = None

    def train_pinv(self):
        self.coef = np.linalg.pinv(self.X) @ self.y
        return self.__mse()

    def train_gradient_descent(
        self,
        learning_rate=0.01,
        max_iterations=1000,
        tolerance=1e-6,
        show_convergence=True,
    ):
        self.coef = np.zeros(self.X.shape[1])

        for i in range(max_iterations):
            y_pred = self.__predict()
            error = y_pred - self.y

            gradient = (1 / self.n_samples) * self.X.T @ error

            # Agregamos térmimnos de regularización
            if self.l2_reg > 0:
                gradient += self.l2_reg * self.coef

            if self.l1_reg > 0:
                gradient += self.l1_reg * np.sign(self.coef)

            self.coef = self.coef - learning_rate * gradient

            # Convergencia: norma del gradiente cercana a cero
            if np.linalg.norm(gradient) < tolerance and show_convergence:
                print(f"Converged at iteration {i}")
                break

        return self.__mse()

    def mse(self, y_pred, y):
        """
        Método para calcular el MSE de nuevas predicciones
        """
        if y_pred.shape != y.shape:
            raise ValueError("Dimensions don't match")

        error = y_pred - y
        return (1 / y_pred.shape[0]) * np.sum(error**2)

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
        return (1 / self.n_samples) * np.sum(error**2)
