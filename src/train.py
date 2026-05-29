import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    roc_curve
)

def prepare_data(train_text, test_text):

    lengths = train_text.apply(lambda x: len(x.split()))
    max_len = int(np.percentile(lengths, 95))

    tokenizer = Tokenizer(num_words=10000)
    tokenizer.fit_on_texts(train_text)

    vocab_size = len(tokenizer.word_index) + 1

    X_train_pad = pad_sequences(
        tokenizer.texts_to_sequences(train_text),
        maxlen=max_len,
        padding="post"
    )

    X_test_pad = pad_sequences(
        tokenizer.texts_to_sequences(test_text),
        maxlen=max_len,
        padding="post"
    )

    return X_train_pad, X_test_pad, vocab_size, max_len

def get_class_weights(y_train):

    classes = np.unique(y_train)

    cw = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )

    return dict(zip(classes, cw))


def get_callbacks():

    return [
        EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6
        )
    ]


def train_model(
    model,
    X_train,
    y_train,
    class_weight,
    callbacks,
    epochs=30,
    batch_size=32
):

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    return history


def evaluate_model(model, X, y):

    y_pred = (model.predict(X) > 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "kappa": cohen_kappa_score(y, y_pred)
    }


def tune_lstm(
    build_lstm,
    vocab_size,
    max_len,
    X_train,
    y_train,
    X_test,
    y_test,
    class_weight,
    callbacks
):

    units_list = [64, 128]
    embed_dims = [64, 128]
    batch_sizes = [32, 64]

    tuning_results = []

    for u in units_list:
        for e in embed_dims:
            for b in batch_sizes:

                model = build_lstm(
                    vocab_size,
                    max_len,
                    units=u,
                    embed_dim=e
                )

                model.fit(
                    X_train,
                    y_train,
                    epochs=20,
                    batch_size=b,
                    class_weight=class_weight,
                    callbacks=callbacks,
                    validation_split=0.1,
                    verbose=0
                )

                metrics = evaluate_model(model, X_test, y_test)

                tuning_results.append({
                    "units": u,
                    "embed_dim": e,
                    "batch_size": b,
                    **metrics
                })

                print(
                    f"units={u}, embed={e}, batch={b} "
                    f"→ f1={metrics['f1']:.4f}"
                )

    return pd.DataFrame(tuning_results).sort_values(
        "f1",
        ascending=False
    )


def find_best_threshold(model, X_test, y_test):

    y_proba = model.predict(X_test).flatten()

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    best_idx = np.argmax(tpr - fpr)

    best_threshold = thresholds[best_idx]

    return best_threshold


def evaluate_threshold(model, X_test, y_test, threshold):

    y_proba = model.predict(X_test).flatten()

    y_pred = (y_proba > threshold).astype(int)

    return {
        "f1": f1_score(y_test, y_pred),
        "kappa": cohen_kappa_score(y_test, y_pred)
    }