"""Central configuration for the Crop-Vision-Abstention project.

Every path, class list and hyper-parameter lives here so that the whole
experiment can be reproduced from one place.
"""
from pathlib import Path

SEED = 42

# ----------------------------------------------------------------------------
# Folder layout (matches the submission structure required by the course)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Dataset" / "raw"            # full (downloaded) images
PV_DIR = DATA / "plantvillage"                # PlantVillage sample
PD_DIR = DATA / "plantdoc"                    # PlantDoc field images
DTD_DIR = DATA / "dtd"                        # texture images (non-leaf)
META_DIR = ROOT / "04_Dataset" / "metadata"   # csv split files
MODEL_DIR = ROOT / "05_Model"
RESULTS = ROOT / "06_Results"
GRAPHS = RESULTS / "Graphs"
CACHE = ROOT / "04_Dataset" / "cache"         # cached logits / features

# ----------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------
# "Known" crops: the model is trained to recognise these (29 classes).
# "Novel" crops: never shown during training -> must be rejected (9 classes).
NOVEL_CROPS = ["Grape", "Orange", "Soybean", "Squash", "Strawberry"]

# The 38 PlantVillage classes (fixed list -> deterministic class indices)
PV_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# PlantDoc folder name -> PlantVillage class name (field photo -> lab class)
PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}

# ----------------------------------------------------------------------------
# Sampling sizes used when downloading (the full data are > 3 GB)
# ----------------------------------------------------------------------------
PV_PER_KNOWN_CLASS = 160     # images kept per known class
PV_PER_NOVEL_CLASS = 60      # images kept per novel class
PD_TRAIN_PER_CLASS = 15      # PlantDoc train images kept per class (+ all test)
DTD_N_IMAGES = 400
IMG_SIZE = 224               # network input size
STORE_SIZE = 256             # images are stored at 256 px (short side)

# ----------------------------------------------------------------------------
# Training hyper-parameters
# ----------------------------------------------------------------------------
BACKBONE = "efficientnet_b0"
EPOCHS = 6
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
TARGET_TPR = 0.95            # keep 95 % of familiar validation images
