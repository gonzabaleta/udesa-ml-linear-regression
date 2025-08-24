from matplotlib import pyplot as plt


def print_title(title):
    print(f"\n{'-' * len(title)}\n{title}\n{'-' * len(title)}")

def print_stats(df, columns):
    # Create header
    print(f"{'Column':<15} {'Mean':<12} {'Std Dev':<12} {'Min':<12} {'Max':<12}")
    print("-" * 63)

    # Print statistics for each column
    for column in columns:
        if column in df.columns:
            col_data = df[column]
            mean_val = col_data.mean()
            std_val = col_data.std()
            min_val = col_data.min()
            max_val = col_data.max()

            print(f"{column:<15} {mean_val:<12.4f} {std_val:<12.4f} {min_val:<12.4f} {max_val:<12.4f}")
        else:
            print(f"{column:<15} {'Column not found'}")


def hist_for_column(df, column, bins=30):
    if column in df.columns:
        plt.hist(df[column], bins=bins, edgecolor='black')
        plt.xlabel(f"{column}")
        plt.axvline(df[column].mean(), color='r', linestyle='dashed', linewidth=1)
        plt.title(f"{column}")
        plt.show()


def savefig(plt, filename):
    plt.savefig(f"../plots/{filename}.png", dpi=300, bbox_inches='tight')

def convert_sqft_to_m2(area, from_unit="sqft"):
    if from_unit == "sqft":
        return area * 0.092903
    elif from_unit == "m2":
        return area
    else:
        raise ValueError("Invalid unit. Must be 'sqft' or 'm2'.")