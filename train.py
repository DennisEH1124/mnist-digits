"""Train a CNN on MNIST and evaluate it."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load and preprocess: scale pixels to [0, 1], add a channel axis.
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32")[..., None] / 255.0
x_test = x_test.astype("float32")[..., None] / 255.0

# 2. Model: two conv/pool blocks learn visual features, dense head classifies.
model = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ]
)
model.summary()
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 3. Train.
history = model.fit(
    x_train, y_train, epochs=8, batch_size=128, validation_split=0.1, verbose=2
)

# 4. Evaluate on the held-out test set.
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}  (loss {test_loss:.4f})")
model.save("digit_model.keras")

# 5. Plots: learning curves.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="validation")
ax[0].set(title="Accuracy", xlabel="epoch")
ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="validation")
ax[1].set(title="Loss", xlabel="epoch")
ax[1].legend()
fig.tight_layout()
fig.savefig("training_curves.png", dpi=120)

# 6. Plots: sample predictions (wrong ones in red) and confusion matrix.
probs = model.predict(x_test, verbose=0)
pred = probs.argmax(axis=1)

fig, axes = plt.subplots(3, 6, figsize=(10, 5.5))
for a, i in zip(axes.ravel(), range(18)):
    a.imshow(x_test[i, :, :, 0], cmap="gray")
    a.set_title(f"pred {pred[i]} / true {y_test[i]}",
                color="green" if pred[i] == y_test[i] else "red", fontsize=9)
    a.axis("off")
fig.tight_layout()
fig.savefig("sample_predictions.png", dpi=120)

cm = np.zeros((10, 10), dtype=int)
np.add.at(cm, (y_test, pred), 1)
fig, a = plt.subplots(figsize=(6, 5))
a.imshow(cm, cmap="Blues")
for r in range(10):
    for c in range(10):
        a.text(c, r, cm[r, c], ha="center", va="center", fontsize=7,
               color="white" if cm[r, c] > cm.max() / 2 else "black")
a.set(title="Confusion matrix", xlabel="predicted", ylabel="true",
      xticks=range(10), yticks=range(10))
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=120)
