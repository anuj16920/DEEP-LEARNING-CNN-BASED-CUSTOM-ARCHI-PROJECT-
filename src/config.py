"""
Central Configuration for Chest X-Ray Pneumonia Detection
All hyperparameters and paths in one place
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base directories
BASE_DIR = Path(__file__).parent.parent.absolute()
DATA_DIR = BASE_DIR / "chest_xray"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for dir_path in [MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data paths
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
VAL_DIR = DATA_DIR / "val"

# Model paths
BEST_MODEL_PATH = MODELS_DIR / "best_model.h5"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.h5"
FINE_TUNED_MODEL_PATH = MODELS_DIR / "fine_tuned_model.h5"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

DATA_CONFIG = {
    "img_size": (224, 224),
    "img_channels": 3,
    "batch_size": 32,
    "num_classes": 1,
    "class_names": ["NORMAL", "PNEUMONIA"],
    "class_indices": {"NORMAL": 0, "PNEUMONIA": 1}
}

# ============================================================================
# MODEL CONFIGURATION (MediNet-X)
# ============================================================================

MODEL_CONFIG = {
    # Architecture
    "stem_channels": 64,
    "stage_channels": [128, 256, 512],
    "stage_depths": [2, 3, 4],  # Number of blocks per stage
    "expansion_factors": [4, 6, 6],  # Inverted bottleneck expansion
    
    # Attention
    "use_se": True,
    "se_reduction": 16,
    "use_spatial_attention": True,
    "window_size": 7,
    "num_heads": 4,
    
    # Regularization
    "dropout_rate": 0.3,
    "stochastic_depth_rate": 0.1,
    "l2_regularization": 1e-5,
    
    # Multi-scale
    "dilation_rates": [1, 2, 4],
    "aspp_rates": [6, 12, 18]
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Basic
    "epochs": 50,
    "initial_lr": 1e-3,
    "min_lr": 1e-7,
    
    # Optimizer
    "optimizer": "AdamW",
    "weight_decay": 0.05,
    "beta1": 0.9,
    "beta2": 0.999,
    
    # Loss
    "loss_function": "focal",  # "focal", "bce", "combined"
    "focal_alpha": 0.25,
    "focal_gamma": 2.0,
    
    # Callbacks
    "early_stopping_patience": 15,
    "reduce_lr_patience": 7,
    "reduce_lr_factor": 0.5,
    
    # Validation
    "validation_split": 0.15,
    "use_validation_from_train": True,  # If no val folder exists
}

# ============================================================================
# AUGMENTATION CONFIGURATION
# ============================================================================

AUGMENTATION_CONFIG = {
    # Basic
    "rescale": 1.0 / 255.0,
    "rotation_range": 25,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.2,
    "zoom_range": 0.2,
    "horizontal_flip": True,
    "vertical_flip": False,  # Usually False for X-rays
    "fill_mode": "nearest",
    
    # Advanced (requires albumentations)
    "use_advanced_augmentation": True,
    "random_brightness": 0.2,
    "random_contrast": 0.2,
    "gaussian_noise": 0.01,
    "coarse_dropout": 0.02,
    
    # MixUp/CutMix
    "use_mixup": True,
    "mixup_alpha": 0.2,
    "use_cutmix": True,
    "cutmix_alpha": 1.0,
}

# ============================================================================
# FINE-TUNING CONFIGURATION
# ============================================================================

FINE_TUNE_CONFIG = {
    "unfreeze_layers": 20,  # Unfreeze last N layers
    "fine_tune_lr": 1e-5,   # 10x lower than initial
    "fine_tune_epochs": 20,
    "gradual_unfreeze": True  # Unfreeze gradually
}

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

INFERENCE_CONFIG = {
    "confidence_threshold": 0.5,
    "uncertainty_estimation": True,
    "mc_dropout_iterations": 10,
    "tta_enabled": True,  # Test-time augmentation
    "tta_iterations": 5
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_data_paths():
    """Validate and return data paths"""
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory not found: {DATA_DIR}\n"
            "Please download the Chest X-Ray dataset from Kaggle and extract to chest_xray/ in the root directory"
        )
    return {
        "train": TRAIN_DIR,
        "test": TEST_DIR,
        "val": VAL_DIR if VAL_DIR.exists() else None
    }

def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("CHEST X-RAY PNEUMONIA DETECTION - CONFIGURATION")
    print("=" * 60)
    print(f"\nData Directory: {DATA_DIR}")
    print(f"Image Size: {DATA_CONFIG['img_size']}")
    print(f"Batch Size: {DATA_CONFIG['batch_size']}")
    print(f"Epochs: {TRAINING_CONFIG['epochs']}")
    print(f"Initial LR: {TRAINING_CONFIG['initial_lr']}")
    print(f"Loss Function: {TRAINING_CONFIG['loss_function']}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()