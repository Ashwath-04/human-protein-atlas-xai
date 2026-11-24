"""Label map and channel definitions for the HPA Image Classification competition."""

NUM_CLASSES = 28

# Index -> name, exactly as defined by the Kaggle competition.
CLASS_NAMES = [
    "Nucleoplasm",
    "Nuclear membrane",
    "Nucleoli",
    "Nucleoli fibrillar center",
    "Nuclear speckles",
    "Nuclear bodies",
    "Endoplasmic reticulum",
    "Golgi apparatus",
    "Peroxisomes",
    "Endosomes",
    "Lysosomes",
    "Intermediate filaments",
    "Actin filaments",
    "Focal adhesion sites",
    "Microtubules",
    "Microtubule ends",
    "Cytokinetic bridge",
    "Mitotic spindle",
    "Microtubule organizing center",
    "Centrosome",
    "Lipid droplets",
    "Plasma membrane",
    "Cell junctions",
    "Mitochondria",
    "Aggresome",
    "Cytosol",
    "Cytoplasmic bodies",
    "Rods & rings",
]

# Channel order used everywhere (files are <id>_<channel>.png).
CHANNELS = ["red", "green", "blue", "yellow"]

CHANNEL_DESCRIPTIONS = {
    "red": "Microtubules (reference marker)",
    "green": "Protein of interest (the localization target)",
    "blue": "Nucleus (DAPI)",
    "yellow": "Endoplasmic reticulum (reference marker)",
}

# Colours for visualising each channel (RGB, 0-255).
CHANNEL_COLORS = {
    "red": (255, 60, 60),
    "green": (60, 255, 60),
    "blue": (70, 110, 255),
    "yellow": (255, 220, 40),
}

DISCLAIMER = (
    "This model is a research/educational prototype for protein localization "
    "classification. Predictions should not be interpreted as definitive biological conclusions."
)
