import matplotlib.pyplot as plt
import math
import pandas as pd
import seaborn as sns

def pairplot(df, columns):
    sns.pairplot(df, vars=columns)
    plt.show()

def plot_correlation_matrix(df):
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.show()

def plot_boxplots(df, cat_variables, target_variable):
    fig, axs = plt.subplots(2, 2, figsize=(12,12))
    axs = axs.flatten()

    for i, cat_feature,in enumerate(cat_variables):
        sns.boxplot(df, x=cat_feature, y=target_variable, ax=axs[i])
        axs[i].set_title(cat_feature)
    plt.show()