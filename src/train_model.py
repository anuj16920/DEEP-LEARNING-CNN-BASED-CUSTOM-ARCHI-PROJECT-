"""
MediNet-X Training Pipeline
Complete training script with advanced callbacks and monitoring
"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    DATA_CONFIG, TRAINING_CONFIG, MODEL_CONFIG,
    get_data_paths, MODELS_DIR, RESULTS_DIR, LOGS_DIR
)
from medinex_architecture import build_medinex, compile_model, FocalLoss
from callbacks import get_callbacks
from data_preprocessing import get_data_generators

# Set random seeds
tf.random.set_seed(42)
np.random.seed(42)


class MediNetXTrainer:
    """Complete training pipeline for MediNet-X"""
    
    def __init__(self):
        self.model = None
        self.history = None
        self.train_generator = None
        self.val_generator = None
        self.test_generator = None
        
    def setup_gpu(self):
        """Configure GPU for training"""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"✅ GPU configured: {len(gpus)} device(s) available")
            except RuntimeError as e:
                print(f"⚠️ GPU setup error: {e}")
        else:
            print("⚠️ No GPU detected. Training will use CPU (slow)")
    
    def prepare_data(self):
        """Prepare data generators"""
        print("\n" + "=" * 70)
        print("DATA PREPARATION")
        print("=" * 70)
        
        data_paths = get_data_paths()
        
        self.train_generator, self.val_generator, self.test_generator, class_weights = \
            get_data_generators(
                data_paths,
                img_size=DATA_CONFIG['img_size'],
                batch_size=DATA_CONFIG['batch_size']
            )
        
        self.class_weights = class_weights
        
        print(f"\n✅ Data generators ready:")
        print(f"   Training samples:   {self.train_generator.samples}")
        print(f"   Validation samples: {self.val_generator.samples}")
        print(f"   Test samples:       {self.test_generator.samples}")
        print(f"   Class weights:      {class_weights}")
        print("=" * 70)
    
    def build_model(self):
        """Build and compile MediNet-X"""
        print("\n" + "=" * 70)
        print("BUILDING MEDINET-X MODEL")
        print("=" * 70)
        
        self.model = build_medinex(
            input_shape=(*DATA_CONFIG['img_size'], DATA_CONFIG['img_channels']),
            num_classes=DATA_CONFIG['num_classes'],
            dropout_rate=MODEL_CONFIG['dropout_rate'],
            stochastic_depth_rate=MODEL_CONFIG['stochastic_depth_rate']
        )
        
        self.model = compile_model(
            self.model,
            config=TRAINING_CONFIG,
            learning_rate=TRAINING_CONFIG['initial_lr'],
            use_focal_loss=(TRAINING_CONFIG['loss_function'] == 'focal')
        )
        
        # Print architecture summary
        self.model.summary()
        
        total_params = self.model.count_params()
        print(f"\n✅ Model built with {total_params:,} parameters")
        print("=" * 70)
    
    def train(self):
        """Execute training"""
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        
        # Setup callbacks
        callbacks = get_callbacks(
            model_dir=MODELS_DIR,
            log_dir=LOGS_DIR,
            config=TRAINING_CONFIG
        )
        
        # Training parameters
        epochs = TRAINING_CONFIG['epochs']
        steps_per_epoch = len(self.train_generator)
        validation_steps = len(self.val_generator)
        
        print(f"\n📊 Training Configuration:")
        print(f"   Epochs:           {epochs}")
        print(f"   Steps/Epoch:      {steps_per_epoch}")
        print(f"   Validation Steps: {validation_steps}")
        print(f"   Initial LR:       {TRAINING_CONFIG['initial_lr']}")
        print(f"   Start Time:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n🚀 Training started...\n")
        
        start_time = time.time()
        
        # Train
        self.history = self.model.fit(
            self.train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=self.val_generator,
            validation_steps=validation_steps,
            class_weight=self.class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        print(f"\n✅ Training completed in {training_time/60:.2f} minutes")
        
        # Save training history
        history_path = RESULTS_DIR / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history.history, f, indent=2)
        print(f"📁 History saved to: {history_path}")
        
        # Save final model
        final_path = MODELS_DIR / 'final_model.h5'
        self.model.save(final_path)
        print(f"📁 Final model saved to: {final_path}")
        
        print("=" * 70)
    
    def evaluate(self):
        """Evaluate on test set"""
        print("\n" + "=" * 70)
        print("FINAL EVALUATION")
        print("=" * 70)
        
        # Load best model
        best_model_path = MODELS_DIR / 'best_model.h5'
        if best_model_path.exists():
            print(f"📦 Loading best model: {best_model_path}")
            model = tf.keras.models.load_model(
                best_model_path,
                custom_objects={
                    'FocalLoss': FocalLoss,
                    'SqueezeExcite': 'src.medinex_architecture.SqueezeExcite',
                    'StochasticDepth': 'src.medinex_architecture.StochasticDepth',
                    'MultiScaleDilatedConv': 'src.medinex_architecture.MultiScaleDilatedConv',
                    'WindowAttention': 'src.medinex_architecture.WindowAttention',
                    'ASPP': 'src.medinex_architecture.ASPP'
                }
            )
        else:
            print("⚠️ Best model not found, using current model")
            model = self.model
        
        # Evaluate
        results = model.evaluate(
            self.test_generator,
            steps=len(self.test_generator),
            verbose=1
        )
        
        metrics_names = model.metrics_names
        print("\n📊 Test Results:")
        print("-" * 70)
        for name, value in zip(metrics_names, results):
            print(f"   {name:20s}: {value:.4f}")
        print("=" * 70)
        
        # Save results
        results_dict = {name: float(value) for name, value in zip(metrics_names, results)}
        results_path = RESULTS_DIR / 'test_results.json'
        with open(results_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        return results_dict
    
    def plot_history(self):
        """Plot training history"""
        print("\n📊 Generating training plots...")
        
        import matplotlib.pyplot as plt
        
        history = self.history.history
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Accuracy
        axes[0, 0].plot(history['accuracy'], label='Train')
        axes[0, 0].plot(history['val_accuracy'], label='Val')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss
        axes[0, 1].plot(history['loss'], label='Train')
        axes[0, 1].plot(history['val_loss'], label='Val')
        axes[0, 1].set_title('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Precision-Recall
        axes[0, 2].plot(history['precision'], label='Train Precision')
        axes[0, 2].plot(history['val_precision'], label='Val Precision')
        axes[0, 2].plot(history['recall'], label='Train Recall')
        axes[0, 2].plot(history['val_recall'], label='Val Recall')
        axes[0, 2].set_title('Precision & Recall')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # AUC
        axes[1, 0].plot(history['auc'], label='Train AUC')
        axes[1, 0].plot(history['val_auc'], label='Val AUC')
        axes[1, 0].set_title('AUC-ROC')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # F1 Score or PR-AUC
        if 'f1_score' in history:
            axes[1, 1].plot(history['f1_score'], label='Train F1')
            axes[1, 1].plot(history['val_f1_score'], label='Val F1')
            axes[1, 1].set_title('F1 Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        elif 'pr_auc' in history:
            axes[1, 1].plot(history['pr_auc'], label='Train PR-AUC')
            axes[1, 1].plot(history['val_pr_auc'], label='Val PR-AUC')
            axes[1, 1].set_title('Precision-Recall AUC')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # Learning rate
        if 'lr' in history:
            axes[1, 2].plot(history['lr'])
            axes[1, 2].set_title('Learning Rate')
            axes[1, 2].set_yscale('log')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = RESULTS_DIR / 'training_history.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to: {plot_path}")
        plt.close()
    
    def run(self):
        """Execute complete training pipeline"""
        print("""
        ╔══════════════════════════════════════════════════════════════════╗
        ║                                                                  ║
        ║           MEDINET-X TRAINING PIPELINE                           ║
        ║           Advanced Pneumonia Detection System                   ║
        ║                                                                  ║
        ╚══════════════════════════════════════════════════════════════════╝
        """)
        
        try:
            self.setup_gpu()
            self.prepare_data()
            self.build_model()
            self.train()
            self.plot_history()
            self.evaluate()
            
            print("""
            ╔══════════════════════════════════════════════════════════════════╗
            ║                     ✅ TRAINING COMPLETE!                        ║
            ╚══════════════════════════════════════════════════════════════════╝
            """)
            
        except Exception as e:
            print(f"\n❌ Training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


def main():
    """Main entry point"""
    trainer = MediNetXTrainer()
    trainer.run()


if __name__ == "__main__":
    main()