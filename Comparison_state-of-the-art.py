# =========================================================
# EN3150 A03 – STEPS 13-19 (transfer-learning) - CORRECTED
# =========================================================
import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preproc
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preproc

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# ------------------------------
# 1. Paths & constants
# ------------------------------
DATA_ROOT = r"C:/Users/ASUS/Downloads/Jute_Pest_Dataset"   # change if needed
OUT_DIR = Path("submission_files")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
EPOCHS = 20
SEED = 42

# Reproducibility (best-effort)
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ------------------------------
# 2. Load the three splits (same as your custom CNN)
# ------------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_ROOT}/train", image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True, seed=SEED, label_mode='int'
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_ROOT}/val", image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False, label_mode='int'
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_ROOT}/test", image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False, label_mode='int'
)

class_names = train_ds.class_names
n_classes = len(class_names)
print(f"\nClasses ({n_classes}): {class_names}\n")

# ------------------------------
# 3. Normalisation functions
#    - custom model expects 0-1 normalization
#    - pretrained nets expect their own preprocess_input
# ------------------------------
def norm01_ds(ds):
    return ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
                  num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

def preprocess_for_resnet(ds):
    # resnet_preproc expects float images in BGR-ish scaled space but using the provided function is preferred
    def _map(x, y):
        x = tf.cast(x, tf.float32)
        return resnet_preproc(x), y
    return ds.map(_map, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

def preprocess_for_vgg(ds):
    def _map(x, y):
        x = tf.cast(x, tf.float32)
        return vgg_preproc(x), y
    return ds.map(_map, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

# Datasets prepared for evaluations/training
train01 = norm01_ds(train_ds)
val01 = norm01_ds(val_ds)
test01 = norm01_ds(test_ds)

train_resnet = preprocess_for_resnet(train_ds)
val_resnet = preprocess_for_resnet(val_ds)
test_resnet = preprocess_for_resnet(test_ds)

train_vgg = preprocess_for_vgg(train_ds)
val_vgg = preprocess_for_vgg(val_ds)
test_vgg = preprocess_for_vgg(test_ds)

# ------------------------------
# 4. Load your already-trained custom CNN
# ------------------------------
custom_path = "custom_cnn_jute.h5"
if not os.path.exists(custom_path):
    raise FileNotFoundError(f"{custom_path} not found in {os.getcwd()}")
custom_model = tf.keras.models.load_model(custom_path)
print("Custom CNN loaded (not retrained).")

# ------------------------------
# 5. Fine-tune helper (takes a base class and dataset preprocessing)
# ------------------------------
def fine_tune(base_cls, name, train_ds_prep, val_ds_prep, input_shape=(128,128,3), epochs=EPOCHS):
    print(f"\n=== Fine-tuning {name} ===")
    base = base_cls(weights='imagenet', include_top=False, input_shape=input_shape)
    base.trainable = False  # Freeze backbone

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)

    model = models.Model(base.input, out)
    model.compile(optimizer=optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    cb = [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    ]
    hist = model.fit(train_ds_prep,
                     validation_data=val_ds_prep,
                     epochs=epochs,
                     callbacks=cb,
                     verbose=1)

    # Save model & per-epoch CSV
    model_file = OUT_DIR / f"{name}_finetuned.h5"
    hist_csv = OUT_DIR / f"{name}_epoch_history.csv"
    model.save(model_file)
    pd.DataFrame(hist.history).to_csv(hist_csv, index=False)

    # Draw and save curves
    df = pd.DataFrame(hist.history)
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(df['loss'], label='train')
    plt.plot(df['val_loss'], label='val')
    plt.title(f'{name} – Loss'); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(df['accuracy'], label='train')
    plt.plot(df['val_accuracy'], label='val')
    plt.title(f'{name} – Accuracy'); plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{name}_curves.png")
    plt.close()

    return model, hist

# Fine-tune ResNet50 and VGG16 using appropriate preprocessed datasets
resnet_model, resnet_hist = fine_tune(ResNet50, "ResNet50", train_resnet, val_resnet)
vgg_model, vgg_hist = fine_tune(VGG16, "VGG16", train_vgg, val_vgg)

# ------------------------------
# 6. Evaluation function (use the dataset passed in)
# ------------------------------
def dataset_labels_array(ds):
    """Return numpy array of labels from a tf.data dataset (no prediction)."""
    labels = []
    for _, y in ds:
        # y may be a tensor batch; convert to numpy and extend
        labels.append(y.numpy())
    if labels:
        return np.concatenate(labels, axis=0)
    return np.array([])

def evaluate(model, ds_eval, name):
    """
    Evaluate model on ds_eval (dataset already preprocessed as the model expects).
    Saves confusion matrix, JSON metrics and returns a metrics dict.
    """
    # collect ground-truth labels
    y_true = dataset_labels_array(ds_eval)

    # predictions
    preds = model.predict(ds_eval, verbose=0)
    if preds.ndim == 1:
        y_pred = (preds > 0.5).astype(int)  # fallback
    else:
        y_pred = np.argmax(preds, axis=1)

    acc = float(np.mean(y_true == y_pred))

    rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # confusion matrix plot
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{name} – Confusion')
    plt.ylabel('True'); plt.xlabel('Pred')
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{name}_confusion.png")
    plt.close()

    # metrics (weighted averages)
    metrics = {
        "test_accuracy": acc,
        "precision": float(rep.get('weighted avg', {}).get('precision', 0.0)),
        "recall": float(rep.get('weighted avg', {}).get('recall', 0.0)),
        "f1": float(rep.get('weighted avg', {}).get('f1-score', 0.0))
    }

    # save json
    with open(OUT_DIR / f"{name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"{name} → Acc: {acc:.4f}")
    return metrics

print("\n--- Evaluation ---")
c_met = evaluate(custom_model, test01, "Custom_CNN")      # custom expects 0-1 norm
r_met = evaluate(resnet_model, test_resnet, "ResNet50")   # resnet expects resnet_preproc
v_met = evaluate(vgg_model, test_vgg, "VGG16")            # vgg expects vgg_preproc

# ------------------------------
# 7. Final comparison table (step 18)
# ------------------------------
comp = pd.DataFrame({
    "Model": ["Custom CNN", "ResNet50 (fine-tuned)", "VGG16 (fine-tuned)"],
    "Test Acc": [c_met['test_accuracy'], r_met['test_accuracy'], v_met['test_accuracy']],
    "Precision": [c_met['precision'], r_met['precision'], v_met['precision']],
    "Recall": [c_met['recall'], r_met['recall'], v_met['recall']],
    "F1": [c_met['f1'], r_met['f1'], v_met['f1']]
})
comp.to_csv(OUT_DIR / "model_comparison.csv", index=False)
print("\n=== Model Comparison ===")
print(comp)

# ------------------------------
# 8. Short text for the report (step 19)
# ------------------------------
txt = f"""
EN3150 A03 – Transfer-Learning Summary
{'='*45}
Dataset : Jute Pest ({n_classes} classes)
Custom CNN loaded from custom_cnn_jute.h5

Step 16 – loss/accuracy per epoch:
  ResNet50: {OUT_DIR/'ResNet50_epoch_history.csv'}
  VGG16  : {OUT_DIR/'VGG16_epoch_history.csv'}

Step 17-18 – test results:
{comp.to_string(index=False)}

Step 19 – Discussion
  • Pre-trained nets (ResNet50 / VGG16) often improve accuracy over a small custom CNN.
  • ResNet50 vs VGG16 performance depends on dataset; report shows exact numbers.
  • Trade-off: pre-trained models are larger & slower at inference; custom model is smaller & faster.
"""
with open(OUT_DIR / "REPORT_SUMMARY.txt", "w", encoding="utf-8") as f:
    f.write(txt)

print(f"\nAll output files are in: {OUT_DIR.resolve()}")
print("Zip this folder + your PDF report and submit.")
