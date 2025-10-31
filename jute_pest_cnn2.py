# =============================================================================
# EN3150 Assignment 03 – FULL SOLUTION
# Simple CNN + Optimizer comparison + Transfer Learning (MobileNetV2 & EfficientNetB0)
# Dataset: Jute_Pest_Dataset (train / val / test folders)
# =============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
layers = keras.layers
models = keras.models
applications = keras.applications
optimizers = keras.optimizers
from sklearn.metrics import classification_report, confusion_matrix

# ------------------------------------------------------------
# 1. SETTINGS & PATHS
# ------------------------------------------------------------
DATA_ROOT = "C:/Users/ASUS/Downloads/Jute_Pest_Dataset"   # <-- CHANGE IF NEEDED
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ------------------------------------------------------------
# 2. LOAD DATASETS (70-15-15 split already in folders)
# ------------------------------------------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    seed=SEED,
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    seed=SEED,
    shuffle=False
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    seed=SEED,
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)
NUM_CLASSES = len(class_names)

# ------------------------------------------------------------
# 3. NORMALISE + CACHE + PREFETCH
# ------------------------------------------------------------
AUTOTUNE = tf.data.AUTOTUNE

def normalize(img, label):
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

train_ds = train_ds.map(normalize, AUTOTUNE).cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.map(normalize, AUTOTUNE).cache().prefetch(AUTOTUNE)
test_ds  = test_ds.map(normalize, AUTOTUNE).prefetch(AUTOTUNE)

# ------------------------------------------------------------
# 4. CUSTOM CNN (exactly the architecture required)
# ------------------------------------------------------------
def build_custom_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model

custom_model = build_custom_cnn()
custom_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n=== CUSTOM CNN ===")
custom_model.summary()

# ------------------------------------------------------------
# 5. TRAIN CUSTOM CNN (20 epochs)
# ------------------------------------------------------------
history_custom = custom_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    verbose=2
)

# ------------------------------------------------------------
# 6. OPTIMIZER COMPARISON (SGD & SGD+Momentum)
# ------------------------------------------------------------
def train_with_optimizer(opt_name, opt_obj):
    model = build_custom_cnn()
    model.compile(optimizer=opt_obj,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    print(f"\n=== TRAINING WITH {opt_name} ===")
    hist = model.fit(train_ds, validation_data=val_ds,
                     epochs=20, verbose=2)
    return model, hist

# SGD (default LR = 0.01)
sgd_model, hist_sgd = train_with_optimizer(
    "SGD (lr=0.01)",
    optimizers.SGD(learning_rate=0.01)
)

# SGD + Momentum
sgdm_model, hist_sgdm = train_with_optimizer(
    "SGD+Momentum (lr=0.01, momentum=0.9)",
    optimizers.SGD(learning_rate=0.01, momentum=0.9)
)

# ------------------------------------------------------------
# 7. PLOT TRAINING CURVES (all three optimizers)
# ------------------------------------------------------------
def plot_history(hist_dict, title):
    plt.figure(figsize=(12,4))
    # Accuracy
    plt.subplot(1,2,1)
    for name, h in hist_dict.items():
        plt.plot(h.history['val_accuracy'], label=f'{name} Val')
        plt.plot(h.history['accuracy'], '--', label=f'{name} Train')
    plt.title(f'{title} – Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()
    # Loss
    plt.subplot(1,2,2)
    for name, h in hist_dict.items():
        plt.plot(h.history['val_loss'], label=f'{name} Val')
        plt.plot(h.history['loss'], '--', label=f'{name} Train')
    plt.title(f'{title} – Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.tight_layout()
    plt.show()

plot_history({
    "Adam": history_custom,
    "SGD": hist_sgd,
    "SGD+M": hist_sgdm
}, "Optimizer Comparison")

# ------------------------------------------------------------
# 8. EVALUATION FUNCTION (accuracy, confusion matrix, report)
# ------------------------------------------------------------
def evaluate_model(model, name):
    # Test accuracy
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"\n[{name}] Test accuracy: {test_acc:.4f}")

    # Predictions
    y_true = np.concatenate([y for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)

    # Classification report
    print("\nClassification Report")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix – {name}')
    plt.ylabel('True'); plt.xlabel('Predicted')
    plt.show()

    return test_acc, y_true, y_pred

print("\n=== EVALUATING CUSTOM CNN (Adam) ===")
custom_acc, _, _ = evaluate_model(custom_model, "Custom CNN (Adam)")

print("\n=== EVALUATING SGD ===")
sgd_acc, _, _ = evaluate_model(sgd_model, "SGD")

print("\n=== EVALUATING SGD+Momentum ===")
sgdm_acc, _, _ = evaluate_model(sgdm_model, "SGD+Momentum")

# ------------------------------------------------------------
# 9. TRANSFER LEARNING – MobileNetV2
# ------------------------------------------------------------
def build_transfer_model(base_model_class, input_shape, fine_tune=False):
    base = base_model_class(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base.trainable = fine_tune
    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model, base

print("\n=== TRANSFER LEARNING – MobileNetV2 ===")
mobilenet, mob_base = build_transfer_model(
    applications.MobileNetV2, (128,128,3), fine_tune=False
)
mobilenet.compile(optimizer=optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

hist_mob = mobilenet.fit(train_ds, validation_data=val_ds,
                         epochs=15, verbose=2)

# Fine-tune last 20 layers
mob_base.trainable = True
for layer in mob_base.layers[:-20]:
    layer.trainable = False
mobilenet.compile(optimizer=optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

hist_mob_ft = mobilenet.fit(train_ds, validation_data=val_ds,
                            epochs=10, verbose=2)

print("\n=== EVALUATING MobileNetV2 (fine-tuned) ===")
mob_acc, _, _ = evaluate_model(mobilenet, "MobileNetV2 (FT)")

# ------------------------------------------------------------
# 10. TRANSFER LEARNING – EfficientNetB0
# ------------------------------------------------------------
print("\n=== TRANSFER LEARNING – EfficientNetB0 ===")
effnet, eff_base = build_transfer_model(
    applications.EfficientNetB0, (128,128,3), fine_tune=False
)
effnet.compile(optimizer=optimizers.Adam(1e-4),
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

hist_eff = effnet.fit(train_ds, validation_data=val_ds,
                      epochs=15, verbose=2)

# Fine-tune last 30 layers
eff_base.trainable = True
for layer in eff_base.layers[:-30]:
    layer.trainable = False
effnet.compile(optimizer=optimizers.Adam(1e-5),
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

hist_eff_ft = effnet.fit(train_ds, validation_data=val_ds,
                         epochs=10, verbose=2)

print("\n=== EVALUATING EfficientNetB0 (fine-tuned) ===")
eff_acc, _, _ = evaluate_model(effnet, "EfficientNetB0 (FT)")

# ------------------------------------------------------------
# 11. SUMMARY TABLE (copy-paste into report)
# ------------------------------------------------------------
print("\n" + "="*70)
print("FINAL PERFORMANCE SUMMARY")
print("="*70)
print(f"{'Model':<30} {'Test Accuracy':<15}")
print("-"*70)
print(f"{'Custom CNN (Adam)':<30} {custom_acc:.4f}")
print(f"{'SGD (lr=0.01)':<30} {sgd_acc:.4f}")
print(f"{'SGD+Momentum':<30} {sgdm_acc:.4f}")
print(f"{'MobileNetV2 (FT)':<30} {mob_acc:.4f}")
print(f"{'EfficientNetB0 (FT)':<30} {eff_acc:.4f}")
print("="*70)

# ------------------------------------------------------------
# 12. SAVE MODELS (optional)
# ------------------------------------------------------------
custom_model.save("custom_cnn_adam.h5")
mobilenet.save("mobilenetv2_finetuned.h5")
effnet.save("efficientnetb0_finetuned.h5")
print("\nModels saved as .h5 files.")