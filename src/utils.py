from matplotlib import pyplot as plt


def convert_sqft_to_m2(area: float, from_unit: str = "sqft") -> float:
    """
    Convierte área de pies cuadrados a metros cuadrados.
    """
    if from_unit == "sqft":
        # Conversión: 1 sqft = 0.092903 m²
        return area * 0.092903
    elif from_unit == "m2":
        return area
    else:
        raise ValueError("Invalid unit. Must be 'sqft' or 'm2'.")
