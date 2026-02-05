"""Advanced Data Preprocessing with Albumentations"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    print("⚠️ Albumentations not installed. Using basic augmentation.")


def get_advanced_augmentation():
    """Get advanced augmentation pipeline"""
    if not ALBUMENTATIONS_AVAILABLE:
        return None
        
    return A.Compose([
        A.Rotate(limit=25, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(10, 50), p=0.3),
        A.GaussianBlur(blur_limit=3, p=0.3),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
    ])


def get_data_generators(data_paths, img_size=(224, 224), batch_size=32):
    """
    Create data generators with augmentation
    
    Returns:
        tuple: (train_gen, val_gen, test_gen, class_weights)
    """
    
    # Basic augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2]
    )
    
    # No augmentation for validation/test
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        str(data_paths['train']),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True,
        seed=42
    )
    
    # Validation
    if data_paths['val'] and Path(data_paths['val']).exists():
        val_generator = val_test_datagen.flow_from_directory(
            str(data_paths['val']),
            target_size=img_size,
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False
        )
    else:
        # Use validation split from training
        print("⚠️ No validation folder found. Using 15% of training data.")
        val_generator = train_datagen.flow_from_directory(
            str(data_paths['train']),
            target_size=img_size,
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False,
            subset='validation',
            validation_split=0.15
        )
        # Recreate train generator with subset
        train_generator = train_datagen.flow_from_directory(
            str(data_paths['train']),
            target_size=img_size,
            batch_size=batch_size,
            class_mode='binary',
            shuffle=True,
            seed=42,
            subset='training',
            validation_split=0.15
        )
    
    # Test generator
    test_generator = val_test_datagen.flow_from_directory(
        str(data_paths['test']),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    # Calculate class weights
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    
    return train_generator, val_generator, test_generator, class_weight_dict