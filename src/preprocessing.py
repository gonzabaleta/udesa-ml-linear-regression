def add_column_status(df, column_name, can_be_zero=True):
    status_col_name = f"{column_name}_status"

    def get_status(value):
        if value > 0:
            return 'presente'
        elif value == 0 and not can_be_zero:
            return 'cero'
        else:
            return 'ausente'

    status = df[column_name].apply(get_status)
    df[status_col_name] = status