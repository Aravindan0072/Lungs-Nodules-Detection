import tensorflow as tf
from keras.applications import EfficientNetB0
from keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from keras.models import Model
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger

# Optimized Configuration
DATA_DIR = 'D:/Lungs-Nodules-Detection/data/processed'
MODEL_PATH = 'efficientnet_lung_model.h5'
FINE_TUNED_MODEL_PATH = 'efficientnet_lung_model_finetuned.h5'
IMG_SIZE = (224, 224)  # EfficientNet default size
BATCH_SIZE = 64
INIT_EPOCHS = 10  # Initial training epochs
FINE_TUNE_EPOCHS = 5  # Fine-tuning epochs
INIT_LR = 0.001
FINE_TUNE_LR = 1e-5

# Enhanced preprocessing
def lung_preprocess(image):
    image = tf.clip_by_value(image, -1000, 400)  # CT value clipping
    image = (image + 1000) / 1400  # Normalize to [0,1] range
    return tf.keras.applications.efficientnet.preprocess_input(image)

# Data augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=lung_preprocess,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.9,1.1],
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    preprocessing_function=lung_preprocess,
    validation_split=0.2
)

# Data generators
train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Build EfficientNetB0 model
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

# Enhanced model head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.2)(x)  # Reduced dropout
x = Dense(128, activation='relu')(x)  # Additional layer
x = Dropout(0.2)(x)
predictions = Dense(len(train_gen.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model initially
base_model.trainable = False

# Initial compilation
model.compile(
    optimizer=Adam(learning_rate=INIT_LR),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_auc', patience=3, mode='max', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
    ModelCheckpoint(MODEL_PATH, monitor='val_auc', save_best_only=True, mode='max'),
    CSVLogger('training_log.csv')
]

# Phase 1: Train the head
print("\n=== Training Head Layers ===")
history = model.fit(
    train_gen,
    steps_per_epoch=len(train_gen),
    validation_data=val_gen,
    validation_steps=len(val_gen),
    epochs=INIT_EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Phase 2: Fine-tune
print("\n=== Fine-Tuning ===")
base_model.trainable = True

# Unfreeze top layers but keep bottom frozen
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=FINE_TUNE_LR),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# Fine-tuning callbacks
fine_tune_callbacks = [
    EarlyStopping(monitor='val_auc', patience=2, mode='max', verbose=1),
    ModelCheckpoint(FINE_TUNED_MODEL_PATH, monitor='val_auc', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, verbose=1)
]

history_fine = model.fit(
    train_gen,
    steps_per_epoch=len(train_gen),
    validation_data=val_gen,
    validation_steps=len(val_gen),
    epochs=INIT_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1] + 1,
    callbacks=fine_tune_callbacks,
    verbose=1
)

# Load best fine-tuned model
model.load_weights(FINE_TUNED_MODEL_PATH)

# Evaluation
print("\n=== Final Evaluation ===")
results = model.evaluate(val_gen)
print(f"Validation Accuracy: {results[1]:.4f}")
print(f"Validation AUC: {results[2]:.4f}")

# Save the complete model
model.save('final_lung_model.h5')