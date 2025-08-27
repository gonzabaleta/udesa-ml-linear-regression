from matplotlib import pyplot as plt


def convert_sqft_to_m2(area, from_unit="sqft"):
    if from_unit == "sqft":
        return area * 0.092903
    elif from_unit == "m2":
        return area
    else:
        raise ValueError("Invalid unit. Must be 'sqft' or 'm2'.")
