import pandas as pd
import numpy as np
import tensorflow as tf

# Load dataset
df_train = pd.read_pickle('./../dataset/dataframe_386_classes.pkl')

num_classes = df_train["class"].nunique()
num_samples = len(df_train)

print(f"Liczba klas: {num_classes}")
print(f"Liczba próbek: {num_samples}")

for spec in df_train["mel_spec"]:
    assert spec.shape == (128, 430), f"Invalid shape: {spec.shape}"
print("All spectrograms have the shape (128, 430).")

# Split dataset
print('splitting dataset...')
from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(
    df_train["mel_spec"].values,
    df_train["class"].values,
    test_size=0.2,
    stratify=df_train["class"].values
)

def normalize_spec(spec):
    mean = np.mean(spec)
    std = np.std(spec) + 1e-6
    return (spec - mean) / std

def data_generator(x_data, y_data):
    for x, y in zip(x_data, y_data):
        x = normalize_spec(x)
        x = x[..., np.newaxis]
        yield x.astype(np.float32), y

print('creating datasets from generator...')
input_shape = (128, 430, 1)
output_signature = (
    tf.TensorSpec(shape=input_shape, dtype=tf.float32),
    tf.TensorSpec(shape=(), dtype=tf.int64)
)

train_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(train_x, train_y),
    output_signature=output_signature
)
test_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(test_x, test_y),
    output_signature=output_signature
)

print('batch...')
BATCHSIZE = 512
train_dataset = train_dataset.batch(BATCHSIZE).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(BATCHSIZE).prefetch(tf.data.AUTOTUNE)

# ML Model
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, Activation, MaxPooling2D, Flatten, Dense, BatchNormalization, GlobalAveragePooling2D, Dropout)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

def create_model(input_shape):
    inputs = Input(shape=input_shape)
    
    x = Conv2D(64, kernel_size=(5, 5), strides=(2, 1), padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(x)
    
    filters = [64, 128, 256, 256]
    kernel_sizes = [(5, 5), (5, 5), (5, 5), (3, 3)]
    
    for filter_count, kernel_size in zip(filters, kernel_sizes):
        x = Conv2D(filter_count, kernel_size=kernel_size, strides=(1, 1), padding='same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(x)
    
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)

    outputs = Dense(219, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    return model

input_shape = (128, 430, 1)
model = create_model(input_shape)
model.summary()

# Configure callbacks
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint("model.h5", save_best_only=True)
early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

# Class wieghts
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(df_train['class']), y=df_train['class'])
class_weights = dict(enumerate(class_weights))

# Train model
model.compile(optimizer=Adam(learning_rate=0.01), loss="sparse_categorical_crossentropy", metrics=['accuracy'])
model.fit(train_dataset, epochs=200, class_weight=class_weights, validation_data=test_dataset, callbacks=[checkpoint_cb, early_stopping, lr_scheduler])

# Evaluate model
model.evaluate(test_dataset)