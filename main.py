
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from autoencoder import build_autoencoder


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load MNIST dataset
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values between 0 and 1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape images
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# Build the AutoEncoder
autoencoder = build_autoencoder()

# Display model architecture
autoencoder.summary()

# Train the model
history = autoencoder.fit(
    x_train,
    x_train,
    epochs=5,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# Reconstruct test images
reconstructed = autoencoder.predict(x_test[:10])

# Display original and reconstructed images
plt.figure(figsize=(12, 4))

for i in range(10):

    # Original image
    plt.subplot(2, 10, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.axis("off")

    # Reconstructed image
    plt.subplot(2, 10, i + 11)
    plt.imshow(reconstructed[i].squeeze(), cmap="gray")
    plt.axis("off")

plt.suptitle("Original Images vs Reconstructed Images")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "reconstructed_images.png")
plt.show()

# Save trained model
autoencoder.save(MODEL_DIR / "autoencoder.keras")

print("AutoEncoder training completed successfully!")
