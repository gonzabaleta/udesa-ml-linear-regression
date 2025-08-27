import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Tuple, Callable


def pairplot(df: pd.DataFrame, columns: List[str]) -> None:
    """
    Genera matriz de scatter plots entre variables.
    """
    sns.pairplot(df, vars=columns)
    plt.show()


def plot_boxplots(
    df: pd.DataFrame, cat_variables: List[str], target_variable: str
) -> None:
    """
    Genera boxplots de variable target por categorías.
    """
    fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    axs = axs.flatten()

    for i, cat_feature in enumerate(cat_variables):
        sns.boxplot(df, x=cat_feature, y=target_variable, ax=axs[i])
        axs[i].set_title(cat_feature)
    plt.tight_layout()
    plt.show()


def plot_missing_data_patterns(
    df: pd.DataFrame, features: List[str], status_columns: List[str]
) -> None:
    """
    Analiza patrones de datos faltantes mediante boxplots.
    """
    nrows = len(features)
    ncols = len(status_columns)

    fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))

    for i, feature in enumerate(features):
        for j, status_col in enumerate(status_columns):
            ax = axs[i, j] if nrows > 1 else axs[j]

            sns.boxplot(
                data=df,
                x=status_col,
                y=feature,
                order=["ausente", "cero", "presente"],
                ax=ax,
            )
            ax.set_xlabel(status_col.replace("_status", "").title())
            ax.set_ylabel(feature if j == 0 else "")
            ax.set_title(f"{feature} vs {status_col}")

    plt.tight_layout()
    plt.show()


def plot_transformations_comparison(
    df: pd.DataFrame,
    features: List[str],
    transformations: List[Tuple[str, Callable]],
    bins: int = 30,
) -> None:
    """
    Compara histogramas de features originales vs transformadas.

    -  df : DataFrame con los datos
    - features : Lista de features a transformar
    - transformations : Lista de tuplas (nombre, función) de transformaciones
    """
    ncols = len(transformations)
    nrows = len(features)

    fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))

    for i, feature in enumerate(features):
        feature_data = df[feature]

        for j, (transformation_name, transformation_func) in enumerate(transformations):
            transformed_data = transformation_func(feature_data)
            ax = axs[i, j]

            ax.hist(transformed_data, bins=bins, alpha=0.7, edgecolor="black")

            if transformation_name == "Original":
                title = f"{feature} (original)"
            elif transformation_name == "Log":
                title = f"$\\ln({feature} + 1)$"
            elif transformation_name == "Box-Cox":
                title = f"Box-Cox({feature}, $\\lambda = 0.3$)"
            elif transformation_name == "Sqrt":
                title = f"$\\sqrt{{{feature}}}$"

            ax.set_title(title)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
