import pandas as pd
import numpy as np


class RegresionLineal:
    def __init__(
        self, X: pd.DataFrame, y: pd.Series, l1_reg: float = 0, l2_reg: float = 0
    ):
        # Validar tipos de entrada
        if not isinstance(X, pd.DataFrame) and not isinstance(X, pd.Series):
            raise TypeError("X must be a DataFrame or a Series")

        if not isinstance(y, pd.Series):
            raise TypeError("y must be a Series")

        # agregamos una feature 'intercept' para el bias
        self.feature_names = (
            ["intercept"] + list(X.columns)
            if isinstance(X, pd.DataFrame)
            else ["intercept"] + [X.name]
        )
        self.target_name = y.name

        # Convertir dataframes a arrays numpy
        X_np = X.values
        y_np = y.values

        # Agregar columna de bias (intercept) como primera columna
        ones = np.ones((X_np.shape[0], 1))
        self.X = np.column_stack((ones, X_np))
        self.y = y_np
        self.n_samples = len(self.y)

        # Parámetros de regularización
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg

        # coeficientes (vector)
        self.coef = None

    def train_pinv(self) -> float:
        """
        Entrena el modelo usando el método de la pseudoinversa.
        Solución analítica: w = (X^T X)^(-1) X^T y

        Devuelve: MSE en train del modelo entrenado
        """
        self.coef = np.linalg.pinv(self.X) @ self.y
        return self.__mse()

    def train_gradient_descent(
        self,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        show_convergence: bool = True,
    ) -> float:
        """
        Entrena el modelo usando gradient descent con regularización.

        - learning_rate : taza de aprendizaje
        - max_iterations : Número máximo de iteraciones
        - tolerance : Tolerancia para convergencia
        - show_convergence : decide si mostrar mensaje de convergencia

        devuelve: MSE en train del modelo entrenado
        """
        # Inicializar coeficientes en cero
        self.coef = np.zeros(self.X.shape[1])

        for i in range(max_iterations):
            y_pred = self.__predict()

            # Calcular gradiente: \Delta{J} = (1/n)X^T(X w - y)
            error = y_pred - self.y
            gradient = (1 / self.n_samples) * self.X.T @ error

            # Agregar términos de regularización
            if self.l2_reg > 0:
                # Ridge: \Delta J_L2 = \lambda_2 w
                gradient += self.l2_reg * self.coef

            if self.l1_reg > 0:
                # LASSO: \Delta J_L1 = \lambda_1 sign(w)
                gradient += self.l1_reg * np.sign(self.coef)

            # Actualizar parámetros
            self.coef = self.coef - learning_rate * gradient

            # Verificar convergencia
            if np.linalg.norm(gradient) < tolerance and show_convergence:
                print(f"Converged at iteration {i}")
                break

        return self.__mse()

    def mse(self, y_pred: np.ndarray, y: np.ndarray) -> float:
        """
        Calcula MSE entre predicciones y ground truth.
        """
        if y_pred.shape != y.shape:
            raise ValueError("Dimensions don't match")

        error = y_pred - y
        return (1 / y_pred.shape[0]) * np.sum(error**2)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Realiza predicciones usando el modelo entrenado, usando los coeficientes actuales.
        """
        if hasattr(X, "values"):  # Si es Series/DataFrame
            X = X.values

        # Asegurar que sea 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)  # Convertir de (n,) a (n, 1)

        # Agregar columna de bias (intercept)
        X = np.hstack((np.ones((X.shape[0], 1)), X))
        return X @ self.coef

    def print_coef(self) -> None:
        """
        Imprime coeficientes del modelo.
        """
        if self.coef is None:
            print(
                "Model not trained yet. Please run train_pinv() or train_gradient_descent()"
            )

        max_feature_length = max(len(feat) for feat in self.feature_names)

        for feature, coef in zip(self.feature_names, self.coef):
            print(f"{feature:<{max_feature_length}} {coef:>12.4f}")

    def __predict(self) -> np.ndarray:
        """
        Devuelve las predicciones internas sobre el conjunto de entrenamiento, usando los coeficientes actuales
        """
        y_pred = self.X @ self.coef
        return y_pred

    def __mse(self) -> float:
        """
        Calcula MSE interno sobre el conjunto de entrenamiento.
        """
        y_pred = self.__predict()
        error = y_pred - self.y
        return (1 / self.n_samples) * np.sum(error**2)
