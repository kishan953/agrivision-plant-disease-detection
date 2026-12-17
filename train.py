"""Train the AgriVision CNN using class-folder image data."""
from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "PlantVillage"
MODEL_DIR = ROOT / "models"
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 123


def main() -> None:
    if not DATA_DIR.is_dir() or not any(DATA_DIR.iterdir()):
        raise SystemExit(
            "No dataset found. Add class subfolders with leaf images under "
            "data/PlantVillage. See README.md for the expected layout."
        )

    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    model = keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(len(class_names), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    MODEL_DIR.mkdir(exist_ok=True)
    model.fit(train_ds, validation_data=val_ds, epochs=10)
    model.save(MODEL_DIR / "agrivision.keras")
    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    print(f"Saved model with {len(class_names)} classes to {MODEL_DIR}")


if __name__ == "__main__":
    main()
