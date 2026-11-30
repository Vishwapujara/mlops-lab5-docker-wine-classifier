"""First wine of each cultivar in the UCI Wine dataset (rows 0, 59 and 130), in schema.FEATURES order."""

from schema import FEATURES

ROWS = {
    "cultivar_1": [14.23, 1.71, 2.43, 15.6, 127, 2.80, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065],
    "cultivar_2": [12.37, 0.94, 1.36, 10.6, 88, 1.98, 0.57, 0.28, 0.42, 1.95, 1.05, 1.82, 520],
    "cultivar_3": [12.86, 1.35, 2.32, 18.0, 122, 1.51, 1.25, 0.21, 0.94, 4.10, 0.76, 1.29, 630],
}
SAMPLES = {cultivar: dict(zip(FEATURES, row)) for cultivar, row in ROWS.items()}
