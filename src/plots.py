import matplotlib.pyplot as plt
import math
import pandas as pd
import seaborn as sns


def pairplot(df, columns):
    sns.pairplot(df, vars=columns)
    plt.show()


def plot_correlation_matrix(df):
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.show()


def plot_boxplots(df, cat_variables, target_variable):
    fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    axs = axs.flatten()

    for (
        i,
        cat_feature,
    ) in enumerate(cat_variables):
        sns.boxplot(df, x=cat_feature, y=target_variable, ax=axs[i])
        axs[i].set_title(cat_feature)
    plt.show()


def plot_missing_data_patterns(df, features, status_columns):
    nrows = len(features)
    ncols = len(status_columns)

    fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))

    for i, feature in enumerate(features):
        y_vals = df[feature]

        for j, status_col in enumerate(status_columns):
            ax = axs[i, j]

            sns.boxplot(
                data=df,
                x=status_col,
                y=feature,
                order=["ausente", "cero", "presente"],
                ax=ax,
            )
            ax.set_xlabel(status_col)
            ax.set_ylabel(feature if j == 0 else "")
            ax.set_title(f"{feature} vs {status_col}")

    plt.tight_layout()
    plt.show()


def plot_transformations_comparison(df, features, transformations, bins=30):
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
