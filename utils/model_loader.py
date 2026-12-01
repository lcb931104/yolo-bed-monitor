import shutil
import tempfile
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import load_model


def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def load_unet_model(model_path: Path):
    model_path = Path(model_path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"模型檔案不存在：{model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"模型路徑不是檔案：{model_path}")

    try:
        if model_path.name.endswith(".keras 的副本"):
            with tempfile.TemporaryDirectory() as temp_dir:
                # Keras requires the .keras extension even for valid archives.
                temp_path = Path(temp_dir) / "model.keras"
                shutil.copyfile(model_path, temp_path)
                return _load_keras_model(temp_path)
        return _load_keras_model(model_path)
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow 載入模型失敗。請確認 .keras 檔案完整、TensorFlow/Keras 版本相容，"
            f"以及路徑可讀取：{model_path}\n原始錯誤：{exc}"
        ) from exc


def _load_keras_model(model_path: Path):
    return load_model(
        model_path,
        compile=False,
        custom_objects={
            "dice_coef": dice_coef,
            "dice_loss": dice_loss,
            "bce_dice_loss": bce_dice_loss,
        },
    )
