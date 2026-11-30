"""Feature and class names shared by the trainer and the API (one source of truth)."""

# The 13 chemical measurements in the UCI Wine dataset, in the order the model expects them.
FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
    "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
    "od280_od315_of_diluted_wines", "proline",
]
# Three grape cultivars grown in the same region of Italy.
CLASSES = ["cultivar_1", "cultivar_2", "cultivar_3"]
