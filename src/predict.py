import argparse
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict emotion from a face image.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=48)
    parser.add_argument(
        "--classes-path",
        type=Path,
        default=None,
        help="Optional path to a classes.txt file saved during training.",
    )
    return parser.parse_args()


def load_class_names(model_path: Path, classes_path: Path | None) -> List[str]:
    if classes_path:
        return classes_path.read_text().splitlines()

    auto_path = model_path.with_suffix(".classes.txt")
    if auto_path.exists():
        return auto_path.read_text().splitlines()

    return []


def prepare_image(image_path: Path, image_size: int) -> np.ndarray:
    image = Image.open(image_path).convert("L").resize((image_size, image_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=(0, -1))
    return array


def main() -> None:
    args = parse_args()

    model = tf.keras.models.load_model(args.model_path)
    image = prepare_image(args.image_path, args.image_size)
    probabilities = model.predict(image, verbose=0)[0]

    class_names = load_class_names(args.model_path, args.classes_path)
    top_index = int(np.argmax(probabilities))

    if class_names:
        label = class_names[top_index]
    else:
        label = str(top_index)

    print(f"Predicted emotion: {label}")
    print("Class probabilities:")
    for idx, prob in enumerate(probabilities):
        name = class_names[idx] if idx < len(class_names) else str(idx)
        print(f"  {name}: {prob:.4f}")


if __name__ == "__main__":
    main()
