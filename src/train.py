import argparse
from pathlib import Path

import tensorflow as tf

from src.data import DataConfig, build_datasets
from src.model import build_cnn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN for face emotion detection.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--model-out", type=Path, default=Path("models/fer_cnn.keras"))
    parser.add_argument("--image-size", type=int, default=48)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DataConfig(
        data_dir=args.data_dir,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
    )
    bundle = build_datasets(config)

    model = build_cnn_model(
        input_shape=(args.image_size, args.image_size, 1),
        num_classes=len(bundle.class_names),
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.model_out),
            save_best_only=True,
        ),
    ]

    model.fit(
        bundle.train,
        validation_data=bundle.val,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_out)

    class_map_path = args.model_out.with_suffix(".classes.txt")
    class_map_path.write_text("\n".join(bundle.class_names))

    print(f"Saved model to {args.model_out}")
    print(f"Saved class names to {class_map_path}")


if __name__ == "__main__":
    main()
