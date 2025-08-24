def train_val_split(df, val_size, random_state=None):
    if not 0 <= val_size <= 1:
        raise ValueError("val_size must be between 0 and 1.")

    train = df.sample(frac=1-val_size, random_state=random_state)
    val = df.drop(train.index)
    return train, val