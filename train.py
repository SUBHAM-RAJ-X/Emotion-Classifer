import os, shutil
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import kagglehub

IMG_SIZE = 128
print(f"TensorFlow version: {tf.__version__}")

# Download dataset if needed
happy_path = "images/happy"
sad_path = "images/sad"
os.makedirs(happy_path, exist_ok=True)
os.makedirs(sad_path, exist_ok=True)

happy_count = len(os.listdir(happy_path))
sad_count = len(os.listdir(sad_path))

if happy_count < 100 or sad_count < 100:
    print("Downloading FER-2013 dataset...")
    dp = kagglehub.dataset_download("msambare/fer2013")
    for split in ["train", "test"]:
        for label in ["happy", "sad"]:
            src = os.path.join(dp, split, label)
            dst = happy_path if label == "happy" else sad_path
            if not os.path.isdir(src):
                continue
            for fname in os.listdir(src):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                # Resize and convert to PNG to avoid deletion by size checks
                img = tf.keras.utils.load_img(
                    os.path.join(src, fname), color_mode="rgb",
                    target_size=(IMG_SIZE, IMG_SIZE)
                )
                out = f"{split}_{os.path.splitext(fname)[0]}.png"
                tf.keras.utils.save_img(os.path.join(dst, out), img)

print(f"Images: {len(os.listdir(happy_path))} happy, {len(os.listdir(sad_path))} sad")

# Load dataset
data = tf.keras.utils.image_dataset_from_directory(
    "images", image_size=(IMG_SIZE, IMG_SIZE), batch_size=64, label_mode="int"
)
data = data.map(lambda x, y: (x / 255.0, y)).cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)

total = len(data)
train = data.take(int(total * 0.7))
val = data.skip(int(total * 0.7)).take(int(total * 0.2))
test = data.skip(int(total * 0.9))

print(f"Batches: {total} | Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

# Build model
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    Conv2D(16, (3, 3), activation="relu"), MaxPooling2D(),
    Conv2D(32, (3, 3), activation="relu"), MaxPooling2D(),
    Conv2D(64, (3, 3), activation="relu"), MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"), Dropout(0.5),
    Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss=tf.losses.BinaryCrossentropy(), metrics=["accuracy"])
model.summary()

# Train
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
print("Training...")
hist = model.fit(train, epochs=10, validation_data=val, callbacks=[early_stop], verbose=1)

# Plot
plt.plot(hist.history["accuracy"], label="train")
plt.plot(hist.history["val_accuracy"], label="val")
plt.legend()
plt.savefig("training_history.png")
plt.close()

# Evaluate
pre, re, acc = tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), tf.keras.metrics.BinaryAccuracy()
for x, y in test:
    yh = model.predict(x, verbose=0)
    pre.update_state(y, yh)
    re.update_state(y, yh)
    acc.update_state(y, yh)
print(f"Precision: {pre.result().numpy():.3f}")
print(f"Recall:    {re.result().numpy():.3f}")
print(f"Accuracy:  {acc.result().numpy():.3f}")

# Save
os.makedirs("models", exist_ok=True)
model.save("models/image_classifier.h5")
print("Model saved to models/image_classifier.h5")
