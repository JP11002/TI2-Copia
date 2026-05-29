import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_training_history(history):

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(history.history['loss'], label='train_loss')
    axes[0].plot(history.history['val_loss'], label='val_loss')

    axes[0].set_title('Loss')
    axes[0].legend()

    # Accuracy
    axes[1].plot(history.history['accuracy'], label='train_acc')
    axes[1].plot(history.history['val_accuracy'], label='val_acc')

    axes[1].set_title('Accuracy')
    axes[1].legend()

    plt.tight_layout()

    return fig


def plot_sentence_lengths(lengths):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(lengths, bins=30)

    ax.set_title("Sentence Length Distribution")
    ax.set_xlabel("Words per sentence")
    ax.set_ylabel("Frequency")

    return fig


def plot_class_distribution(y):

    fig, ax = plt.subplots(figsize=(6, 4))

    pd.Series(y).value_counts().plot(
        kind='bar',
        ax=ax
    )

    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")

    return fig


def plot_confusion_matrix(cm):

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")

    ax.set_title("Confusion Matrix")

    return fig


def plot_model_comparison(df_results):

    fig, ax = plt.subplots(figsize=(10, 5))

    df_results[['accuracy', 'f1', 'kappa']].plot(
        kind='bar',
        ax=ax
    )

    ax.set_title("Model Comparison")
    ax.set_ylabel("Score")

    plt.xticks(rotation=0)

    return fig