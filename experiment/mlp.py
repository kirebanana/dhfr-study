"""Tune a small nonlinear predictor without splitting variants of the same parent."""

from itertools import product

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


HIDDEN = (32,)
PENALTIES = (0.1, 10.0, 100.0, 1000.0)
EPOCHS = (2, 5, 20, 60, 120)
SEEDS = (17, 42, 91)
BATCH_SIZE = 256
LEARNING_RATE = 0.001


def epoch_predictions(x_train, y_train, x_test, penalty, epochs):
    """Return one prediction vector per requested epoch, averaged over initializations."""
    predictions = np.zeros((len(epochs), len(x_test)))
    for seed in SEEDS:
        model = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam",
                             loss="squared_error", alpha=penalty, batch_size=BATCH_SIZE,
                             learning_rate_init=LEARNING_RATE, early_stopping=False,
                             random_state=np.random.RandomState(seed))
        cursor = 0
        for row, epoch in enumerate(epochs):
            for _ in range(cursor, epoch):
                model.partial_fit(x_train, y_train)
            predictions[row] += model.predict(x_test)
            cursor = epoch
    return predictions / len(SEEDS)


def scaled_split(features, train, test):
    scaler = StandardScaler().fit(features[train])
    return scaler.transform(features[train]), scaler.transform(features[test])


def tune_mlp(features, target, train, splits, score_errors):
    candidates = list(product(PENALTIES, EPOCHS))
    errors = np.empty((len(candidates), len(train)))
    for inner_train, validation in splits:
        x_train, x_val = scaled_split(features, train[inner_train], train[validation])
        for row, penalty in enumerate(PENALTIES):
            predicted = epoch_predictions(x_train, target[train[inner_train]], x_val, penalty, EPOCHS)
            start = row * len(EPOCHS)
            errors[start:start + len(EPOCHS), validation] = np.abs(predicted - target[train[validation]])
    scores = [score_errors(error) for error in errors]
    best = int(np.argmin(scores))
    return candidates[best], scores[best]


def predict_mlp(features, target, train, test, penalty, epochs):
    x_train, x_test = scaled_split(features, train, test)
    return epoch_predictions(x_train, target[train], x_test, penalty, [epochs])[0]
