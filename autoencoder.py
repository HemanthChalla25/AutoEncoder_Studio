
import tensorflow as tf
from tensorflow.keras import layers, models


def build_autoencoder():

    # Encoder: compress the input image
    encoder = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu")
    ])

    # Decoder: reconstruct the original image
    decoder = models.Sequential([
        layers.Input(shape=(32,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(784, activation="sigmoid"),
        layers.Reshape((28, 28, 1))
    ])

    # Complete AutoEncoder
    inputs = layers.Input(shape=(28, 28, 1))
    encoded = encoder(inputs)
    decoded = decoder(encoded)

    autoencoder = models.Model(inputs, decoded)

    autoencoder.compile(
        optimizer="adam",
        loss="binary_crossentropy"
    )

    return autoencoder
