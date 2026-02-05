"""Fine-tuning script for MediNet-X"""

import tensorflow as tf
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from config import TRAINING_CONFIG, DATA_CONFIG, MODELS_DIR
from medinex_architecture import FocalLoss, compile_model
from data_preprocessing import get_data_generators, get_data_paths


def fine_tune_model(model_path='models/best_model.h5',
                   epochs=20,
                   unfreeze_layers=20):
    """
    Fine-tune model by unfreezing deeper layers
    
    Args:
        model_path: Path to trained model
        epochs: Fine-tuning epochs
        unfreeze_layers: Number of layers to unfreeze from end
    """
    
    print("=" * 70)
    print("MEDINET-X FINE-TUNING")
    print("=" * 70)
    
    # Load model
    print(f"\n📦 Loading model from {model_path}")
    custom_objects = {
        'FocalLoss': FocalLoss,
        'SqueezeExcite': 'src.medinex_architecture.SqueezeExcite',
        'StochasticDepth': 'src.medinex_architecture.StochasticDepth',
        'MultiScaleDilatedConv': 'src.medinex_architecture.MultiScaleDilatedConv',
        'WindowAttention': 'src.medinex_architecture.WindowAttention',
        'ASPP': 'src.medinex_architecture.ASPP'
    }
    
    model = tf.keras.models.load_model(
        model_path,
        custom_objects=custom_objects
    )
    
    # Unfreeze layers
    print(f"\n🔓 Unfreezing last {unfreeze_layers} layers...")
    for layer in model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in model.layers[-unfreeze_layers:]:
        layer.trainable = True
    
    trainable_count = sum([tf.size(w).numpy() for w in model.trainable_weights])
    print(f"Trainable parameters: {trainable_count:,}")
    
    # Recompile with lower learning rate
    print(f"\n⚙️ Recompiling with lr={TRAINING_CONFIG['initial_lr'] / 10}")
    model = compile_model(
        model,
        config=TRAINING_CONFIG,
        learning_rate=TRAINING_CONFIG['initial_lr'] / 10,  # 10x lower
        use_focal_loss=True
    )
    
    # Get data
    data_paths = get_data_paths()
    train_gen, val_gen, test_gen, class_weights = get_data_generators(
        data_paths,
        img_size=DATA_CONFIG['img_size'],
        batch_size=DATA_CONFIG['batch_size']
    )
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / 'fine_tuned_model.h5'),
            monitor='val_recall',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-8,
            verbose=1
        )
    ]
    
    # Fine-tune
    print(f"\n🚀 Fine-tuning for {epochs} epochs...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\n📊 Evaluating fine-tuned model...")
    results = model.evaluate(test_gen, verbose=0)
    metrics = dict(zip(model.metrics_names, results))
    
    print("\nTest Results:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    print(f"\n✅ Fine-tuned model saved to: {MODELS_DIR / 'fine_tuned_model.h5'}")
    
    return model, history


if __name__ == "__main__":
    fine_tune_model()