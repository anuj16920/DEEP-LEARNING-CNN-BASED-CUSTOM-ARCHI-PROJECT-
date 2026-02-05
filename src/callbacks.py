"""
Custom Callbacks for MediNet-X Training
Advanced monitoring and checkpointing
"""

import tensorflow as tf
from tensorflow.keras import callbacks
import json
import numpy as np
from pathlib import Path


class MetricsLogger(callbacks.Callback):
    """Log detailed metrics to JSON file"""
    
    def __init__(self, log_file):
        super().__init__()
        self.log_file = log_file
        self.history = {}
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for key, value in logs.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(float(value))
        
        # Save to file
        with open(self.log_file, 'w') as f:
            json.dump(self.history, f, indent=2)


class EarlyStoppingWithMinEpochs(callbacks.EarlyStopping):
    """Early stopping that waits for minimum epochs before activating"""
    
    def __init__(self, min_epochs=10, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = min_epochs
        
    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.min_epochs:
            return
        super().on_epoch_end(epoch, logs)


class ReduceLROnPlateauWithCooldown(callbacks.ReduceLROnPlateau):
    """Reduce LR with cooldown period"""
    
    def __init__(self, cooldown=3, **kwargs):
        super().__init__(**kwargs)
        self.cooldown = cooldown
        self.cooldown_counter = 0
        
    def on_epoch_end(self, epoch, logs=None):
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return
        
        current = logs.get(self.monitor)
        if current is None:
            return
            
        if self.monitor_op(current, self.best):
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                old_lr = float(self.model.optimizer.learning_rate)
                if old_lr > self.min_lr:
                    new_lr = old_lr * self.factor
                    new_lr = max(new_lr, self.min_lr)
                    self.model.optimizer.learning_rate.assign(new_lr)
                    print(f"\n🔴 Reducing learning rate to {new_lr:.2e}")
                    self.cooldown_counter = self.cooldown
                    self.wait = 0


class ModelCheckpointWithBackup(callbacks.ModelCheckpoint):
    """Save checkpoint with backup of previous best"""
    
    def __init__(self, backup_dir, **kwargs):
        super().__init__(**kwargs)
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
    def _save_model(self, epoch, batch, logs):
        # Backup previous best
        filepath = Path(self.filepath)
        if filepath.exists():
            import shutil
            backup_path = self.backup_dir / f"backup_{filepath.name}"
            shutil.copy2(filepath, backup_path)
            
        super()._save_model(epoch, batch, logs)


def get_callbacks(model_dir, log_dir, config):
    """
    Get all callbacks for training
    
    Args:
        model_dir: Directory to save models
        log_dir: Directory for logs
        config: Training configuration dict
    
    Returns:
        list: List of callbacks
    """
    
    model_dir = Path(model_dir)
    log_dir = Path(log_dir)
    
    callback_list = []
    
    # 1. Model checkpoint - save best model
    checkpoint_path = model_dir / 'best_model.h5'
    checkpoint = callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor='val_recall',  # Optimize for recall (minimize false negatives)
        mode='max',
        save_best_only=True,
        verbose=1,
        save_weights_only=False
    )
    callback_list.append(checkpoint)
    
    # 2. Backup checkpoint every 5 epochs
    backup_checkpoint = callbacks.ModelCheckpoint(
        filepath=str(model_dir / 'checkpoint_epoch_{epoch:03d}.h5'),
        save_freq='epoch',
        verbose=0
    )
    callback_list.append(backup_checkpoint)
    
    # 3. Early stopping
    early_stop = EarlyStoppingWithMinEpochs(
        min_epochs=10,
        monitor='val_loss',
        patience=config.get('early_stopping_patience', 15),
        restore_best_weights=True,
        verbose=1
    )
    callback_list.append(early_stop)
    
    # 4. Learning rate reduction
    reduce_lr = ReduceLROnPlateauWithCooldown(
        monitor='val_loss',
        factor=config.get('reduce_lr_factor', 0.5),
        patience=config.get('reduce_lr_patience', 7),
        min_lr=config.get('min_lr', 1e-7),
        cooldown=3,
        verbose=1
    )
    callback_list.append(reduce_lr)
    
    # 5. TensorBoard
    tensorboard = callbacks.TensorBoard(
        log_dir=str(log_dir),
        histogram_freq=1,
        write_graph=True,
        write_images=False,
        update_freq='epoch',
        profile_batch=0
    )
    callback_list.append(tensorboard)
    
    # 6. CSV Logger
    csv_path = log_dir / 'training_log.csv'
    csv_logger = callbacks.CSVLogger(str(csv_path), separator=',', append=False)
    callback_list.append(csv_logger)
    
    # 7. JSON Metrics Logger
    json_path = log_dir / 'metrics.json'
    json_logger = MetricsLogger(str(json_path))
    callback_list.append(json_logger)
    
    # 8. Terminate on NaN
    terminate_nan = callbacks.TerminateOnNaN()
    callback_list.append(terminate_nan)
    
    return callback_list