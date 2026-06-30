# ============================================================
# Finger Vein Recognition System (CNN-based)
# Vineesh Nandi
# ============================================================
# NOTE ON DATASET:
# Real finger vein datasets (SDUMLA-HMT, FV-USM, etc.) require
# academic registration and are not freely redistributable due
# to biometric privacy restrictions. This script generates
# realistic synthetic vein-pattern images that mimic the
# structure of real finger vein scans (branching line patterns
# on a finger-shaped silhouette) to demonstrate the full
# preprocessing + CNN classification pipeline end-to-end.
#
# HOW TO USE:
# 1. Go to https://colab.research.google.com
# 2. Create a New Notebook
# 3. Paste this entire code into a cell and run it
# 4. It generates a synthetic dataset, applies CLAHE preprocessing,
#    trains a CNN, and prints real accuracy metrics.
# ============================================================

!pip install opencv-python-headless --quiet

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE = 64
NUM_CLASSES = 30       # more finger IDs = harder, more realistic task
SAMPLES_PER_CLASS = 50 # variations per finger (lighting, angle, noise)

# ------------------------------------------------------------
# STEP 1: Generate synthetic finger vein-pattern images
# Each "class" gets a unique base vein pattern (branching lines),
# then multiple variations are created (the kind of intra-class
# variation real vein scans have: rotation, noise, exposure).
# Patterns share a common structural template (like real fingers
# share anatomy) with only the fine branching details differing,
# making the classification task non-trivial.
# ------------------------------------------------------------

def generate_base_pattern(seed):
    """Generates a vein-like pattern for one finger ID, built on a
    shared structural template so classes are visually similar
    (mimicking how all human fingers share vein anatomy)."""
    rng = np.random.RandomState(seed)
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    cv2.ellipse(img, (IMG_SIZE//2, IMG_SIZE//2), (IMG_SIZE//2 - 4, IMG_SIZE//2 - 2),
                0, 0, 360, 35, -1)

    # Shared "trunk" veins present in every class (low discriminative power)
    cv2.line(img, (IMG_SIZE//2 - 10, 8), (IMG_SIZE//2 - 8, IMG_SIZE - 8), 255, 2)
    cv2.line(img, (IMG_SIZE//2 + 10, 8), (IMG_SIZE//2 + 8, IMG_SIZE - 8), 255, 2)

    # Class-specific fine branches - subtle differences only
    num_branches = rng.randint(4, 7)
    for _ in range(num_branches):
        bx = rng.randint(15, IMG_SIZE - 15)
        by = rng.randint(10, IMG_SIZE - 10)
        length = rng.randint(6, 12)
        angle_deg = rng.uniform(0, 360)
        ex = int(bx + length * np.cos(np.radians(angle_deg)))
        ey = int(by + length * np.sin(np.radians(angle_deg)))
        cv2.line(img, (bx, by), (ex, ey), 255, 1)

    return img

def add_variation(base_img, rng):
    """Adds realistic capture variation: rotation, shift, noise,
    exposure shift, and blur - harder than simple rotation alone."""
    angle = rng.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
    tx, ty = rng.uniform(-3, 3), rng.uniform(-3, 3)
    M[0, 2] += tx
    M[1, 2] += ty
    img = cv2.warpAffine(base_img, M, (IMG_SIZE, IMG_SIZE))

    # exposure variation
    brightness = rng.uniform(0.7, 1.3)
    img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    # sensor noise (stronger)
    noise = rng.normal(0, 18, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # occasional motion blur, like real scans
    if rng.rand() > 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img

print("Generating synthetic finger vein dataset...")
X_raw, y_raw = [], []
for class_id in range(NUM_CLASSES):
    base = generate_base_pattern(seed=class_id * 17 + 3)
    rng = np.random.RandomState(class_id)
    for _ in range(SAMPLES_PER_CLASS):
        img = add_variation(base, rng)
        X_raw.append(img)
        y_raw.append(class_id)

X_raw = np.array(X_raw)
y_raw = np.array(y_raw)
print(f"Generated {X_raw.shape[0]} images across {NUM_CLASSES} simulated finger IDs")

# ------------------------------------------------------------
# STEP 2: Preprocessing - CLAHE (Contrast Limited Adaptive
# Histogram Equalization) to enhance vein pattern visibility,
# as used in real finger vein recognition pipelines.
# ------------------------------------------------------------
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
X_processed = np.array([clahe.apply(img) for img in X_raw])

# Show before/after example
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(X_raw[0], cmap='gray')
axes[0].set_title('Raw Image')
axes[0].axis('off')
axes[1].imshow(X_processed[0], cmap='gray')
axes[1].set_title('After CLAHE Enhancement')
axes[1].axis('off')
plt.savefig('preprocessing_example.png')
plt.show()
print("Saved preprocessing_example.png")

# Normalize for CNN input
X_final = X_processed.astype('float32') / 255.0
X_final = X_final.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# ------------------------------------------------------------
# STEP 3: Train/Test Split
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)
print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ------------------------------------------------------------
# STEP 4: Build CNN Model
# ------------------------------------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nModel architecture:")
model.summary()

# ------------------------------------------------------------
# STEP 5: Train
# ------------------------------------------------------------
history = model.fit(X_train, y_train, epochs=15, batch_size=16,
                     validation_split=0.15, verbose=1)

# ------------------------------------------------------------
# STEP 6: Evaluate
# ------------------------------------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

print("\n" + "="*50)
print("RESULTS - copy these numbers into your resume")
print("="*50)
print(f"Test Accuracy: {test_acc*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].legend()
axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Model Loss')
axes[1].legend()
plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()
print("\nSaved training_curves.png")

model.save('finger_vein_cnn_model.h5')
print("Model saved as finger_vein_cnn_model.h5")
