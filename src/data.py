from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import tensorflow as tf


@dataclass
class DataConfig:
    data_dir: Path
    image_size: Tuple[int, int] = (48, 48)
    batch_size: int = 64
    seed: int = 42


@dataclass
class DatasetBundle:
    train: tf.data.Dataset
    val: tf.data.Dataset
    class_names: Tuple[str, ...]


def build_datasets(config: DataConfig) -> DatasetBundle:
    train_dir = config.data_dir / "train"
    val_dir = config.data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Expected train/ and val/ directories inside the dataset root."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
        shuffle=False,
    )

    class_names = tuple(train_ds.class_names)
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    def normalize(images, labels):
        return normalization_layer(images), labels

    train_ds = (
        train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )

    return DatasetBundle(train=train_ds, val=val_ds, class_names=class_names)
