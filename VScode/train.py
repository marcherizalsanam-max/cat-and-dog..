from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from model import DigitClassifier

CHECKPOINT = Path(__file__).with_name("weights.npz")


def load_split():
    x, y = load_digits(return_X_y=True)
    return train_test_split(x / 16.0, y, test_size=0.2, random_state=42, stratify=y)


def main():
    x_train, _, y_train, _ = load_split()
    model = DigitClassifier()
    for epoch in range(1, 201):
        loss = model.train_step(x_train, y_train, learning_rate=0.5)
        if epoch % 50 == 0:
            print(f"Epoch {epoch:3d} | Train loss: {loss:.4f}")
    np.savez(CHECKPOINT, weights=model.weights, bias=model.bias)


if __name__ == "__main__":
    main()
