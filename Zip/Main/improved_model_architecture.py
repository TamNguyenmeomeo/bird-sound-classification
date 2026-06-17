import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB7, EfficientNetV2L
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as efficientnetv2_preprocess

try:
    from tensorflow.keras import ops
except ImportError:
    ops = None

class ImprovedBirdClassifier:
    """Kiến trúc mô hình cải tiến cho phân loại tiếng chim"""
    
    def __init__(self, 
                 img_shape=(128, 256, 1),
                 n_classes=264,
                 backbone='efficientnet_b7',
                 use_attention=True,
                 use_mixup=True):
        self.img_shape = img_shape
        self.n_classes = n_classes
        self.backbone = backbone
        self.use_attention = use_attention
        self.use_mixup = use_mixup

    def create_attention_block(self, x, reduction_ratio=8):
        """Tạo Squeeze-and-Excitation attention block"""
        channel_axis = -1
        channels = x.shape[channel_axis]
        
        # Squeeze
        se = layers.GlobalAveragePooling2D()(x)
        se = layers.Reshape((1, 1, channels))(se)
        
        # Excitation
        se = layers.Dense(channels // reduction_ratio, activation='relu')(se)
        se = layers.Dense(channels, activation='sigmoid')(se)
        
        # Scale
        x = layers.Multiply()([x, se])
        return x

    def create_cbam_attention(self, x):
        """Channel and Spatial Attention Module (CBAM)"""
        # Channel Attention
        avg_pool = layers.GlobalAveragePooling2D(keepdims=True)(x)
        max_pool = layers.GlobalMaxPooling2D(keepdims=True)(x)
        
        channels = x.shape[-1]
        shared_dense1 = layers.Dense(channels // 8, activation='relu')
        shared_dense2 = layers.Dense(channels)
        
        avg_out = shared_dense2(shared_dense1(avg_pool))
        max_out = shared_dense2(shared_dense1(max_pool))
        
        channel_attention = layers.Activation('sigmoid')(layers.Add()([avg_out, max_out]))
        x = layers.Multiply()([x, channel_attention])
        
        # Spatial Attention
        if ops is not None:
            avg_pool_spatial = ops.mean(x, axis=-1, keepdims=True)
            max_pool_spatial = ops.max(x, axis=-1, keepdims=True)
        else:
            avg_pool_spatial = tf.reduce_mean(x, axis=-1, keepdims=True)
            max_pool_spatial = tf.reduce_max(x, axis=-1, keepdims=True)
        spatial_concat = layers.Concatenate(axis=-1)([avg_pool_spatial, max_pool_spatial])
        spatial_attention = layers.Conv2D(1, (7, 7), padding='same', activation='sigmoid')(spatial_concat)
        
        x = layers.Multiply()([x, spatial_attention])
        return x

    def create_backbone(self, inputs):
        """Tạo backbone CNN"""
        # Chuyển grayscale sang RGB
        if ops is not None:
            x = layers.Lambda(lambda x: ops.tile(x, [1, 1, 1, 3]))(inputs)
        else:
            x = layers.Lambda(lambda x: tf.image.grayscale_to_rgb(x))(inputs)
        x = layers.Resizing(224, 224)(x)
        
        if self.backbone == 'efficientnet_b7':
            x = layers.Lambda(efficientnet_preprocess)(x)
            base_model = EfficientNetB7(
                include_top=False,
                weights='imagenet',
                input_shape=(224, 224, 3)
            )
            preprocess_fn = efficientnet_preprocess
        elif self.backbone == 'efficientnetv2_l':
            x = layers.Lambda(efficientnetv2_preprocess)(x)
            base_model = EfficientNetV2L(
                include_top=False,
                weights='imagenet',
                input_shape=(224, 224, 3)
            )
            preprocess_fn = efficientnetv2_preprocess
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone}")
        
        # Fine-tuning strategy
        base_model.trainable = True
        fine_tune_at = len(base_model.layers) // 3  # Unfreeze top 2/3 layers
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        x = base_model(x)
        return x

    def create_temporal_module(self, features):
        """Tạo module xử lý temporal với LSTM + Attention"""
        # Reshape để phù hợp với LSTM
        feature_dim = features.shape[-1]
        
        # Giả sử features có shape (batch, feature_dim)
        # Reshape thành (batch, 1, feature_dim) cho LSTM
        x = layers.Reshape((1, feature_dim))(features)
        
        # Bidirectional LSTM
        lstm_out = layers.Bidirectional(
            layers.LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
        )(x)
        
        if self.use_attention:
            # Self-attention mechanism
            attention_weights = layers.Dense(512, activation='tanh')(lstm_out)
            attention_weights = layers.Dense(1, activation='softmax')(attention_weights)
            attended_features = layers.Multiply()([lstm_out, attention_weights])
            x = layers.GlobalAveragePooling1D()(attended_features)
        else:
            x = layers.GlobalAveragePooling1D()(lstm_out)
        
        return x

    def create_classifier_head(self, features):
        """Tạo classifier head với regularization"""
        x = layers.Dense(512, activation='relu')(features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(256, activation='relu')(features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.n_classes, name='predictions')(x)
        return outputs

    def create_model(self, learning_rate=1e-4):
        """Tạo mô hình hoàn chỉnh"""
        inputs = layers.Input(shape=self.img_shape, dtype=tf.float32, name='input_image')
        
        # Backbone CNN
        features = self.create_backbone(inputs)
        
        # Attention mechanism (optional)
        if self.use_attention:
            features = self.create_cbam_attention(features)
        
        # Global pooling
        features = layers.GlobalAveragePooling2D()(features)
        
        # Temporal processing
        temporal_features = self.create_temporal_module(features)
        
        # Classifier
        outputs = self.create_classifier_head(temporal_features)
        
        # Create model
        model = Model(inputs=inputs, outputs=outputs, name='ImprovedBirdClassifier')
        
        # Compile với advanced optimizer
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-4,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.CategoricalCrossentropy(
                from_logits=True,
                label_smoothing=0.1
            ),
            metrics=[
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc'),
                tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top5_acc')
            ]
        )
        
        return model

    def create_ensemble_model(self, models_config):
        """Tạo ensemble của nhiều mô hình"""
        inputs = layers.Input(shape=self.img_shape, dtype=tf.float32)
        
        model_outputs = []
        for config in models_config:
            # Tạo từng mô hình con
            backbone = config.get('backbone', 'efficientnet_b7')
            use_attention = config.get('use_attention', True)
            
            # Tạo features
            if backbone == 'efficientnet_b7':
                if ops is not None:
                    x = layers.Lambda(lambda x: ops.tile(x, [1, 1, 1, 3]))(inputs)
                else:
                    x = layers.Lambda(lambda x: tf.image.grayscale_to_rgb(x))(inputs)
                x = layers.Resizing(224, 224)(x)
                x = layers.Lambda(efficientnet_preprocess)(x)
                base_model = EfficientNetB7(include_top=False, weights='imagenet')
                features = base_model(x)
            
            # Attention
            if use_attention:
                features = self.create_cbam_attention(features)
            
            # Pool và classify
            features = layers.GlobalAveragePooling2D()(features)
            temporal_features = self.create_temporal_module(features)
            model_output = self.create_classifier_head(temporal_features)
            
            model_outputs.append(model_output)
        
        # Ensemble averaging
        if len(model_outputs) > 1:
            ensemble_output = layers.Average()(model_outputs)
        else:
            ensemble_output = model_outputs[0]
        
        ensemble_model = Model(inputs=inputs, outputs=ensemble_output, name='EnsembleBirdClassifier')
        return ensemble_model


class AdvancedTrainingConfig:
    """Cấu hình huấn luyện nâng cao"""
    
    def __init__(self):
        self.learning_rate_schedule = self.create_lr_schedule()
        self.callbacks = self.create_callbacks()
    
    def create_lr_schedule(self):
        """Tạo learning rate schedule"""
        def scheduler(epoch, lr):
            if epoch < 10:
                return lr
            elif epoch < 30:
                return lr * 0.9
            elif epoch < 60:
                return lr * 0.8
            else:
                return lr * 0.7
        
        return tf.keras.callbacks.LearningRateScheduler(scheduler)
    
    def create_cosine_schedule(self, initial_lr=1e-4, total_epochs=100):
        """Cosine annealing schedule"""
        return tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=total_epochs,
            alpha=0.1
        )
    
    def create_callbacks(self, model_path="best_model.h5", log_path="training.csv"):
        """Tạo callbacks nâng cao"""
        callbacks = [
            # Model checkpoint
            tf.keras.callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=True,
                verbose=1
            ),
            
            # Early stopping
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce LR on plateau
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV Logger
            tf.keras.callbacks.CSVLogger(log_path),
            
            # Learning rate schedule
            self.learning_rate_schedule
        ]
        
        return callbacks


# Ví dụ sử dụng
def create_improved_model_pipeline():
    """Tạo pipeline mô hình cải tiến"""
    
    # Cấu hình mô hình
    model_builder = ImprovedBirdClassifier(
        img_shape=(128, 256, 1),
        n_classes=264,
        backbone='efficientnet_b7',
        use_attention=True
    )
    
    # Tạo mô hình
    model = model_builder.create_model(learning_rate=1e-4)
    
    # Cấu hình training
    training_config = AdvancedTrainingConfig()
    callbacks = training_config.create_callbacks()
    
    return model, callbacks

def create_ensemble_pipeline():
    """Tạo ensemble pipeline"""
    models_config = [
        {'backbone': 'efficientnet_b7', 'use_attention': True},
        {'backbone': 'efficientnet_b7', 'use_attention': False},
    ]
    
    model_builder = ImprovedBirdClassifier()
    ensemble_model = model_builder.create_ensemble_model(models_config)
    
    return ensemble_model
