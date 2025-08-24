def train_val_split(df, val_size):
    """
    Split the data into training and validation sets.
    """
    train_size = 1 - val_size
    train = df.sample(frac=train_size)
    val = df.drop(train.index)
    return train, val