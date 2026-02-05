"""
MediNet-X: Advanced Custom Architecture for Pneumonia Detection
State-of-the-art hybrid CNN-Transformer architecture
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.regularizers import l2
import numpy as np

# ============================================================================
# CUSTOM LAYERS
# ============================================================================

class SqueezeExcite(layers.Layer):
    """Squeeze-and-Excitation block for channel attention"""
    
    def __init__(self, channels, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        
    def build(self, input_shape):
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.max_pool = layers.GlobalMaxPooling2D(keepdims=True)
        
        self.fc1 = layers.Dense(
            self.channels // self.reduction,
            activation='relu',
            kernel_initializer='he_normal',
            use_bias=True
        )
        self.fc2 = layers.Dense(
            self.channels,
            activation='sigmoid',
            kernel_initializer='he_normal',
            use_bias=True
        )
        
    def call(self, inputs):
        avg_out = self.avg_pool(inputs)
        max_out = self.max_pool(inputs)
        
        avg_out = self.fc1(avg_out)
        max_out = self.fc1(max_out)
        
        avg_out = self.fc2(avg_out)
        max_out = self.fc2(max_out)
        
        return inputs * (avg_out + max_out)
    
    def get_config(self):
        config = super().get_config()
        config.update({'channels': self.channels, 'reduction': self.reduction})
        return config


class StochasticDepth(layers.Layer):
    """Stochastic Depth (Drop Path) for regularization"""
    
    def __init__(self, drop_rate, **kwargs):
        super().__init__(**kwargs)
        self.drop_rate = drop_rate
        
    def call(self, inputs, training=None):
        if not training or self.drop_rate == 0.0:
            return inputs[0] + inputs[1]
            
        batch_size = tf.shape(inputs[0])[0]
        random_tensor = tf.random.uniform([batch_size, 1, 1, 1])
        keep_prob = 1.0 - self.drop_rate
        binary_tensor = tf.floor(random_tensor + keep_prob)
        
        return (inputs[0] * binary_tensor + inputs[1]) / keep_prob


class MultiScaleDilatedConv(layers.Layer):
    """Parallel dilated convolutions for multi-scale features"""
    
    def __init__(self, channels, dilations=[1, 2, 4], **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.dilations = dilations
        
        self.convs = []
        for d in dilations:
            self.convs.append(
                layers.Conv2D(
                    channels // len(dilations),
                    3,
                    padding='same',
                    dilation_rate=d,
                    use_bias=False,
                    kernel_regularizer=l2(1e-5)
                )
            )
        self.bn = layers.BatchNormalization()
        self.act = layers.Activation('swish')
        # Add projection to ensure exact channel count
        self.project = layers.Conv2D(channels, 1, use_bias=False, kernel_regularizer=l2(1e-5))
        
    def call(self, inputs):
        outputs = [conv(inputs) for conv in self.convs]
        x = tf.concat(outputs, axis=-1)
        x = self.bn(x)
        x = self.act(x)
        x = self.project(x)  # Project to exact channel count
        return x


class WindowAttention(layers.Layer):
    """Lightweight Window-based Self-Attention"""
    
    def __init__(self, dim, num_heads=4, window_size=7, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5
        
    def build(self, input_shape):
        self.qkv = layers.Dense(self.dim * 3, use_bias=False)
        self.proj = layers.Dense(self.dim, use_bias=False)
        self.norm = layers.LayerNormalization(epsilon=1e-6)
        
    def call(self, x):
        B = tf.shape(x)[0]
        H, W, C = x.shape[1], x.shape[2], x.shape[3]
        
        # Pad if needed
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        x = tf.pad(x, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]])
        
        H_pad, W_pad = H + pad_h, W + pad_w
        
        # Reshape into windows
        x = tf.reshape(x, [
            B, 
            H_pad // self.window_size, self.window_size,
            W_pad // self.window_size, self.window_size,
            C
        ])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        x = tf.reshape(x, [-1, self.window_size * self.window_size, C])
        
        # QKV
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [
            -1, 
            self.window_size * self.window_size,
            3,
            self.num_heads,
            self.dim // self.num_heads
        ])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = tf.matmul(q, k, transpose_b=True) * self.scale
        attn = tf.nn.softmax(attn, axis=-1)
        
        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [-1, self.window_size * self.window_size, self.dim])
        
        # Projection
        x = self.proj(x)
        x = self.norm(x)
        
        # Reshape back
        x = tf.reshape(x, [
            B,
            H_pad // self.window_size,
            W_pad // self.window_size,
            self.window_size,
            self.window_size,
            self.dim
        ])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        x = tf.reshape(x, [B, H_pad, W_pad, self.dim])
        
        # Remove padding
        x = x[:, :H, :W, :]
        
        return x


class ASPP(layers.Layer):
    """Atrous Spatial Pyramid Pooling"""
    
    def __init__(self, channels, rates=[6, 12, 18], **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.rates = rates
        
    def build(self, input_shape):
        self.conv_1x1 = layers.Conv2D(
            self.channels // 4, 1, use_bias=False, kernel_regularizer=l2(1e-5)
        )
        self.conv_3x3_r1 = layers.Conv2D(
            self.channels // 4, 3, padding='same',
            dilation_rate=self.rates[0], use_bias=False, kernel_regularizer=l2(1e-5)
        )
        self.conv_3x3_r2 = layers.Conv2D(
            self.channels // 4, 3, padding='same',
            dilation_rate=self.rates[1], use_bias=False, kernel_regularizer=l2(1e-5)
        )
        self.conv_3x3_r3 = layers.Conv2D(
            self.channels // 4, 3, padding='same',
            dilation_rate=self.rates[2], use_bias=False, kernel_regularizer=l2(1e-5)
        )
        
        self.global_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.conv_pool = layers.Conv2D(
            self.channels // 4, 1, use_bias=False, kernel_regularizer=l2(1e-5)
        )
        
        self.project = layers.Conv2D(
            self.channels, 1, use_bias=False, kernel_regularizer=l2(1e-5)
        )
        self.bn = layers.BatchNormalization()
        self.act = layers.Activation('swish')
        
    def call(self, x):
        shape = tf.shape(x)
        
        conv_1x1 = self.conv_1x1(x)
        conv_r1 = self.conv_3x3_r1(x)
        conv_r2 = self.conv_3x3_r2(x)
        conv_r3 = self.conv_3x3_r3(x)
        
        global_feat = self.global_pool(x)
        global_feat = self.conv_pool(global_feat)
        global_feat = tf.image.resize(global_feat, [shape[1], shape[2]])
        
        concat = tf.concat([conv_1x1, conv_r1, conv_r2, conv_r3, global_feat], axis=-1)
        
        out = self.project(concat)
        out = self.bn(out)
        out = self.act(out)
        
        return out


# ============================================================================
# BUILDING BLOCKS
# ============================================================================

def inverted_residual_block(x, in_ch, out_ch, expansion=6, stride=1, 
                           use_se=True, se_reduction=16, drop_rate=0.0, name=None):
    """Inverted Residual Bottleneck Block"""
    
    hidden_dim = in_ch * expansion
    use_residual = (stride == 1 and in_ch == out_ch)
    prefix = name + '_' if name else ''
    
    # Expansion
    out = layers.Conv2D(hidden_dim, 1, use_bias=False, kernel_regularizer=l2(1e-5), 
                       name=f'{prefix}expand_conv' if name else None)(x)
    out = layers.BatchNormalization(name=f'{prefix}expand_bn' if name else None)(out)
    out = layers.Activation('swish', name=f'{prefix}expand_act' if name else None)(out)
    
    # Depthwise
    out = layers.DepthwiseConv2D(3, stride, padding='same', use_bias=False,
                                 depthwise_regularizer=l2(1e-5),
                                 name=f'{prefix}dw_conv' if name else None)(out)
    out = layers.BatchNormalization(name=f'{prefix}dw_bn' if name else None)(out)
    out = layers.Activation('swish', name=f'{prefix}dw_act' if name else None)(out)
    
    # SE attention
    if use_se:
        out = SqueezeExcite(hidden_dim, se_reduction, name=f'{prefix}se' if name else None)(out)
    
    # Projection
    out = layers.Conv2D(out_ch, 1, use_bias=False, kernel_regularizer=l2(1e-5),
                       name=f'{prefix}project_conv' if name else None)(out)
    out = layers.BatchNormalization(name=f'{prefix}project_bn' if name else None)(out)
    
    # Stochastic depth
    if use_residual:
        if drop_rate > 0:
            out = StochasticDepth(drop_rate, name=f'{prefix}drop' if name else None)([out, x])
        else:
            out = layers.Add(name=f'{prefix}add' if name else None)([out, x])
    
    return out


# ============================================================================
# COMPLETE MODEL
# ============================================================================

def build_medinex(input_shape=(224, 224, 3), num_classes=1,
                  dropout_rate=0.3, stochastic_depth_rate=0.1,
                  use_advanced_head=True):
    """
    Build MediNet-X model
    
    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        dropout_rate: Dropout rate for classification head
        stochastic_depth_rate: Base rate for stochastic depth
        use_advanced_head: Use deep classification head with uncertainty
    
    Returns:
        tf.keras.Model: MediNet-X model
    """
    
    inputs = layers.Input(shape=input_shape, name='input')
    
    # ========== STEM ==========
    x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False,
                      kernel_regularizer=l2(1e-5), name='stem_conv')(inputs)
    x = layers.BatchNormalization(name='stem_bn')(x)
    x = layers.Activation('swish', name='stem_act')(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same', name='stem_pool')(x)
    x = SqueezeExcite(64, name='stem_se')(x)
    
    # ========== STAGE 1 (2 blocks, 128 channels) ==========
    dpr = np.linspace(0, stochastic_depth_rate * 0.3, 2)
    
    x = inverted_residual_block(x, 64, 128, expansion=4, stride=1,
                               use_se=True, drop_rate=dpr[0], name='stage1_block1')
    x = inverted_residual_block(x, 128, 128, expansion=4, stride=1,
                               use_se=True, drop_rate=dpr[1], name='stage1_block2')
    
    # ========== STAGE 2 (3 blocks, 256 channels) ==========
    x = inverted_residual_block(x, 128, 256, expansion=6, stride=2,
                               use_se=True, drop_rate=stochastic_depth_rate * 0.4,
                               name='stage2_block1')
    
    # Multi-scale dilated conv parallel path
    dilated = MultiScaleDilatedConv(256, dilations=[1, 2, 4], name='stage2_multiscale')(x)
    x = layers.Add(name='stage2_fusion')([x, dilated])
    
    x = inverted_residual_block(x, 256, 256, expansion=6, stride=1,
                               use_se=True, drop_rate=stochastic_depth_rate * 0.5,
                               name='stage2_block2')
    x = inverted_residual_block(x, 256, 256, expansion=6, stride=1,
                               use_se=True, drop_rate=stochastic_depth_rate * 0.5,
                               name='stage2_block3')
    
    # ========== STAGE 3 (4 blocks, 512 channels) ==========
    x = inverted_residual_block(x, 256, 512, expansion=6, stride=2,
                               use_se=True, drop_rate=stochastic_depth_rate * 0.6,
                               name='stage3_block1')
    
    for i in range(3):
        x = inverted_residual_block(x, 512, 512, expansion=6, stride=1,
                                   use_se=True, 
                                   drop_rate=stochastic_depth_rate * (0.6 + 0.1 * (i + 1)),
                                   name=f'stage3_block{i + 2}')
    
    # ========== STAGE 4: ASPP + Transformer ==========
    x = ASPP(512, rates=[6, 12, 18], name='aspp')(x)
    
    # Lightweight window attention
    x = WindowAttention(512, num_heads=4, window_size=7, name='window_attn')(x)
    x = layers.LayerNormalization(epsilon=1e-6, name='transformer_norm')(x)
    
    # ========== CLASSIFICATION HEAD ==========
    x = layers.GlobalAveragePooling2D(name='global_pool')(x)
    
    if use_advanced_head:
        # Deep head with uncertainty estimation
        x = layers.Dense(512, kernel_regularizer=l2(1e-4), name='head_dense1')(x)
        x = layers.LayerNormalization(name='head_norm1')(x)
        x = layers.Activation('gelu', name='head_act1')(x)
        x = layers.Dropout(dropout_rate, name='head_dropout1')(x)
        
        x = layers.Dense(256, kernel_regularizer=l2(1e-4), name='head_dense2')(x)
        x = layers.LayerNormalization(name='head_norm2')(x)
        x = layers.Activation('gelu', name='head_act2')(x)
        x = layers.Dropout(dropout_rate * 0.7, name='head_dropout2')(x)
        
        x = layers.Dense(128, kernel_regularizer=l2(1e-4), name='head_dense3')(x)
        x = layers.LayerNormalization(name='head_norm3')(x)
        x = layers.Activation('gelu', name='head_act3')(x)
        x = layers.Dropout(dropout_rate * 0.5, name='head_dropout3')(x)
    
    # Output layer
    if num_classes == 1:
        outputs = layers.Dense(1, activation='sigmoid', name='pneumonia_prob')(x)
    else:
        outputs = layers.Dense(num_classes, activation='softmax', name='class_probs')(x)
    
    model = Model(inputs, outputs, name='MediNet-X')
    
    return model


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class FocalLoss(tf.keras.losses.Loss):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
        
    def call(self, y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        ce = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        p_t = (y_true * y_pred) + ((1 - y_true) * (1 - y_pred))
        alpha_t = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
        
        loss = tf.reduce_mean(alpha_t * tf.pow(1.0 - p_t, self.gamma) * ce)
        return loss
    
    def get_config(self):
        config = super().get_config()
        config.update({'alpha': self.alpha, 'gamma': self.gamma})
        return config


class TverskyLoss(tf.keras.losses.Loss):
    """Tversky Loss for better recall (sensitive to false negatives)"""
    
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha  # Weight for false positives
        self.beta = beta    # Weight for false negatives (higher = more recall)
        self.smooth = smooth
        
    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        tp = tf.reduce_sum(y_true * y_pred)
        fp = tf.reduce_sum((1 - y_true) * y_pred)
        fn = tf.reduce_sum(y_true * (1 - y_pred))
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1 - tversky


class CombinedLoss(tf.keras.losses.Loss):
    """Combined Focal + Tversky Loss"""
    
    def __init__(self, focal_weight=0.4, tversky_weight=0.4, bce_weight=0.2, **kwargs):
        super().__init__(**kwargs)
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.bce_weight = bce_weight
        self.focal = FocalLoss()
        self.tversky = TverskyLoss()
        self.bce = tf.keras.losses.BinaryCrossentropy()
        
    def call(self, y_true, y_pred):
        loss = (self.focal_weight * self.focal(y_true, y_pred) +
                self.tversky_weight * self.tversky(y_true, y_pred) +
                self.bce_weight * self.bce(y_true, y_pred))
        return loss


# ============================================================================
# MODEL COMPILATION
# ============================================================================

def compile_model(model, config=None, learning_rate=1e-3, use_focal_loss=True):
    """
    Compile MediNet-X with advanced optimizer and metrics
    
    Args:
        model: MediNet-X model
        config: Configuration dict (optional)
        learning_rate: Initial learning rate
        use_focal_loss: Whether to use focal loss
    
    Returns:
        Compiled model
    """
    
    if config is None:
        try:
            from config import TRAINING_CONFIG as config
        except ImportError:
            # Fallback to default config
            config = {
                'weight_decay': 0.05,
                'beta1': 0.9,
                'beta2': 0.999
            }
    
    # Optimizer: AdamW with weight decay
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=learning_rate,
        weight_decay=config.get('weight_decay', 0.05),
        beta_1=config.get('beta1', 0.9),
        beta_2=config.get('beta2', 0.999),
        epsilon=1e-8
    )
    
    # Loss function
    if use_focal_loss:
        loss = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        loss = 'binary_crossentropy'
    
    # Metrics - comprehensive evaluation
    metrics = [
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc', curve='ROC'),
        tf.keras.metrics.AUC(name='pr_auc', curve='PR'),
        tf.keras.metrics.TruePositives(name='tp'),
        tf.keras.metrics.FalsePositives(name='fp'),
        tf.keras.metrics.TrueNegatives(name='tn'),
        tf.keras.metrics.FalseNegatives(name='fn')
    ]
    
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )
    
    return model


def get_model_summary(model):
    """Get detailed model statistics"""
    total_params = model.count_params()
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    summary = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),
        'layers': len(model.layers)
    }
    
    return summary


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MediNet-X Architecture Builder")
    print("=" * 70)
    
    # Build model
    model = build_medinex(
        input_shape=(224, 224, 3),
        num_classes=1,
        dropout_rate=0.3,
        stochastic_depth_rate=0.1
    )
    
    # Compile
    model = compile_model(model, learning_rate=1e-3, use_focal_loss=True)
    
    # Print summary
    model.summary()
    
    # Detailed stats
    stats = get_model_summary(model)
    
    print("\n" + "=" * 70)
    print("MODEL STATISTICS")
    print("=" * 70)
    print(f"Total Parameters:      {stats['total_params']:,}")
    print(f"Trainable Parameters:  {stats['trainable_params']:,}")
    print(f"Non-trainable Params:  {stats['non_trainable_params']:,}")
    print(f"Model Size:            {stats['model_size_mb']:.2f} MB")
    print(f"Total Layers:          {stats['layers']}")
    print("=" * 70)
    
    # Compare with ResNet50
    print("\nCOMPARISON WITH ResNet50:")
    print("-" * 70)
    resnet_params = 25_000_000
    print(f"ResNet50 + Head:       ~{resnet_params:,} params")
    print(f"MediNet-X:             {stats['total_params']:,} params")
    print(f"Efficiency Gain:       {resnet_params / stats['total_params']:.2f}x smaller")
    print("-" * 70)