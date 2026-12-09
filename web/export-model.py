from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import onnx
import tensorflow as tf
import tf2onnx


def load_model(model_path):
    with TemporaryDirectory() as directory, ZipFile(model_path) as source:
        weights_bytes = BytesIO(source.read("model.weights.h5"))
        with h5py.File(weights_bytes, "r+") as weights:
            windows_paths = sorted((key for key in weights if "\\" in key), key=lambda key: key.count("\\"))
            for name in windows_paths:
                normalized = name.replace("\\", "/")
                weights.require_group(normalized.rpartition("/")[0])
                weights.move(name, normalized)

        portable_model = Path(directory) / model_path.name
        with ZipFile(portable_model, "w") as target:
            for name in source.namelist():
                target.writestr(name, weights_bytes.getvalue() if name == "model.weights.h5" else source.read(name))
        return tf.keras.models.load_model(portable_model, compile=False)


def main():
    web = Path(__file__).resolve().parent
    model = load_model(web.parent / "models" / "final_model.keras")
    signature = [tf.TensorSpec((1, 224, 224, 3), tf.float32, name="input_image")]

    @tf.function(input_signature=signature)
    def predict(images):
        return model(images, training=False)

    graph, _ = tf2onnx.convert.from_function(predict, input_signature=signature, opset=13)
    onnx.checker.check_model(graph)
    onnx.save_model(graph, web / "crop-doctor.onnx")


if __name__ == "__main__":
    main()
