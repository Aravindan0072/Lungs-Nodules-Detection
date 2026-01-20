import tensorflow as tf
from keras.applications import InceptionV3
from keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from keras.models import Model
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np

# Hyperparameters
DATA_DIR = 'D:/Lungs-Nodules-Detection/data/processed'
MODEL_PATH = 'inceptionv3_lung_model.h5'
IMG_SIZE = (299, 299)
BATCH_SIZE = 64  # Increased batch size
EPOCHS = 10      # Reduced epochs
INIT_LR = 0.001  # Higher initial learning rate

# Efficient preprocessing
def lung_preprocess(image):
    image = tf.clip_by_value(image, -1000, 400)
    return (image + 1000) / 1400

# Optimized augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=lung_preprocess,
    rotation_range=10,      # Reduced augmentation
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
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

# Optimized model architecture
base_model = InceptionV3(
    weights='imagenet',
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

# Efficient top layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(len(train_gen.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# Optimized compilation
model.compile(
    optimizer=Adam(learning_rate=INIT_LR),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Aggressive callbacks
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=3, mode='max', restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True)
]

# Efficient training
history = model.fit(
    train_gen,
    steps_per_epoch=len(train_gen),
    validation_data=val_gen,
    validation_steps=len(val_gen),
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Quick evaluation
model.load_weights(MODEL_PATH)
loss, accuracy = model.evaluate(val_gen)
print(f"\nValidation Accuracy: {accuracy:.4f}")