import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import numpy as np

# Helper function to get the correct accuracy key from Keras history
def get_acc_keys(history):
    """Checks for 'accuracy' or 'acc' in history keys."""
    if 'accuracy' in history.history:
        return 'accuracy', 'val_accuracy'
    elif 'acc' in history.history:
        return 'acc', 'val_acc'
    else:
        raise KeyError("Could not find 'accuracy' or 'acc' keys in training history.")

# --- Load and Preprocess CIFAR-10 data ---

# Load CIFAR-10 and use a subset for faster training
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
num_classes = 10
input_shape = x_train.shape[1:]

# Use only 10,000 training and 2,000 test samples for speed
x_train = x_train[:10000]
y_train = y_train[:10000]
x_test = x_test[:2000]
y_test = y_test[:2000]

# Normalize and one-hot encode
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# --- a. Load in a pre-trained CNN model ---
# Using VGG16 pre-trained on ImageNet, without the top classification layers
# Note: VGG16 expects 224x224, but Keras can adapt it to 32x32 for CIFAR-10.
print("1. Loading VGG16 convolutional base...")
base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)

# --- b. Freeze parameters in the base layers ---
for layer in base_model.layers:
    layer.trainable = False
print("2. Frozen base model layers.")

# --- c. Add a custom classifier ---

# Reduce dense layer size for speed
x = base_model.output
x = Flatten()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.summary()

# --- d. Train classifier layers (Phase 1: Training the Head) ---
INITIAL_EPOCHS = 2
BATCH_SIZE = 64


model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\n3. Training the custom classifier (Frozen Base)...")
history = model.fit(x_train, y_train,
                    batch_size=BATCH_SIZE,
                    epochs=INITIAL_EPOCHS,
                    validation_data=(x_test, y_test),
                    verbose=2)

# --- e. Fine-tune (Phase 2: Unfreeze and Fine-tune) ---
FINE_TUNE_EPOCHS = 2
total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS

# Unfreeze some top layers of the base model (e.g., the last block)
# For VGG16, we unfreeze from layer 15 onwards (often 'block4_conv1')
print("\n4. Unfreezing top layers for fine-tuning...")
for layer in base_model.layers:
    if layer.name.startswith('block5') or layer.name.startswith('block4'):
        layer.trainable = True
    else:
        layer.trainable = False # Keep earlier layers frozen

# Re-compile the model with a very low learning rate
model.compile(optimizer=Adam(learning_rate=0.00001), # Very low LR is critical
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Fine-tune the model

print("5. Fine-tuning the model...")
history_fine = model.fit(x_train, y_train,
                         batch_size=BATCH_SIZE,
                         epochs=total_epochs, # Total epochs
                         initial_epoch=history.epoch[-1], # Start from the last epoch
                         validation_data=(x_test, y_test),
                         verbose=2)

# --- Combine Histories and Plot ---

# Resolve the key mismatch error
acc_key, val_acc_key = get_acc_keys(history)
fine_tune_acc_key, fine_tune_val_acc_key = get_acc_keys(history_fine)

# Combine Accuracy (The fix for KeyError is here)
history.history[acc_key].extend(history_fine.history[fine_tune_acc_key])
history.history[val_acc_key].extend(history_fine.history[fine_tune_val_acc_key])

# Combine Loss
history.history['loss'].extend(history_fine.history['loss'])
history.history['val_loss'].extend(history_fine.history['val_loss'])


# Plotting
plt.figure(figsize=(14, 5))
epochs_range = range(1, total_epochs + 1)

# Ensure all lists are the same length as epochs_range
train_acc = history.history[acc_key][:total_epochs]
val_acc = history.history[val_acc_key][:total_epochs]
train_loss = history.history['loss'][:total_epochs]
val_loss = history.history['val_loss'][:total_epochs]

# Plotting Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.axvline(x=INITIAL_EPOCHS, color='r', linestyle='--', label='Fine-tune Start')
plt.title('Training and Validation Accuracy (Transfer Learning)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True)

# Plotting Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.axvline(x=INITIAL_EPOCHS, color='r', linestyle='--', label='Fine-tune Start')
plt.title('Training and Validation Loss (Transfer Learning)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.show()

# Final Evaluation
print("\nFinal Evaluation:")
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Final Test Loss: {loss:.4f}")
print(f"Final Test Accuracy: {accuracy:.4f}")