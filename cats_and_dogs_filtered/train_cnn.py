"""Train a binary CNN on Dataset/train and Dataset/validation."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent / "Dataset"
MODEL_PATH = APP_DIR / "cat_dog_cnn.keras"
IMAGE_SIZE = (96, 96)
CLASS_NAMES = ["cats", "dogs"]  # The sigmoid output is the probability of dog.
SEED = 42
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def read_rgb(path):
    # Some .jpg files contain BMP data. Pillow detects the format from the bytes.
    filename = np.asarray(path).item().decode("utf-8")
    with Image.open(filename) as image:
        return np.asarray(image.convert("RGB"))


def load_image(path, label):
    rgb = tf.numpy_function(read_rgb, [path], tf.uint8)
    rgb.set_shape((None, None, 3))
    return tf.image.resize(rgb, IMAGE_SIZE), label


def load_images(split, shuffle):
    paths, labels = [], []
    for label, name in enumerate(CLASS_NAMES):
        folder = DATA_DIR / split / name
        files = sorted(
            p for p in folder.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
        )
        if not files:
            raise ValueError(f"No images found in {folder}")
        paths.extend(str(p) for p in files)
        labels.extend([label] * len(files))

    print(f"Found {len(paths)} images in {split}.")
    binary_labels = tf.constant(labels, dtype=tf.float32)[:, None]
    images = tf.data.Dataset.from_tensor_slices((paths, binary_labels))
    if shuffle:
        images = images.shuffle(len(paths), seed=SEED)
    images = images.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return images.batch(32).prefetch(tf.data.AUTOTUNE)


def build_model():
    model = keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal"),
        layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    keras.utils.set_random_seed(SEED)
    train_images = load_images("train", shuffle=True)
    validation_images = load_images("validation", shuffle=False)

    model = build_model()
    model.fit(
        train_images,
        validation_data=validation_images,
        shuffle=False,  # The training dataset already shuffles the images.
        epochs=15,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                MODEL_PATH, monitor="val_loss", save_best_only=True
            ),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4),
        ],
        verbose=2,
    )
    print(f"Saved the model with the lowest validation loss to {MODEL_PATH}")


if __name__ == "__main__":
    main()
