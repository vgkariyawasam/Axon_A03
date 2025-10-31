# Import libraries
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "C:/Users/ASUS/Downloads/Jute_Pest_Dataset/train",
    image_size=(128, 128),
    batch_size=32
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "C:/Users/ASUS/Downloads/Jute_Pest_Dataset/val",
    image_size=(128, 128),
    batch_size=32
)
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "C:/Users/ASUS/Downloads/Jute_Pest_Dataset/test",
    image_size=(128, 128),
    batch_size=32
)

# Save the class names BEFORE mapping/prefetching
class_names = train_ds.class_names
print("Class labels:", class_names)

# Normalize + Prefetch
AUTOTUNE = tf.data.AUTOTUNE
def normalize_img(image, label):
    return tf.cast(image, tf.float32) / 255.0, label

train_ds = train_ds.map(normalize_img).cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.map(normalize_img).cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.map(normalize_img).cache().prefetch(buffer_size=AUTOTUNE)
# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_names), activation='softmax')

])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20
)

# ADD THIS LINE HERE (after training is done)
model.save('custom_cnn_jute.h5')
print("Custom model saved as 'custom_cnn_jute.h5'")

# Plot accuracy and loss
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title('Accuracy vs Epochs')
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss vs Epochs')
plt.show()

# Evaluate on test set
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.2f}")
