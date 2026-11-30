"""Common Keras binary FNN; no data loading or hospital-specific state."""
import numpy as np
import tensorflow as tf


def build_model(input_dim, seed=42):
    if input_dim < 1:
        raise ValueError("input_dim must be positive")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3, seed=seed),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3, seed=seed + 1),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy")
    return model


def dataset(x, y, batch_size=256, training=False, seed=42):
    """Bound dataset threads so CPU runs remain practical on Windows."""
    data = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        data = data.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.experimental_deterministic = True
    return data.batch(batch_size).with_options(options).prefetch(1)


def probabilities(model, x, batch_size=4096):
    return np.concatenate([model(x[i:i + batch_size], training=False).numpy().ravel()
                           for i in range(0, len(x), batch_size)])
