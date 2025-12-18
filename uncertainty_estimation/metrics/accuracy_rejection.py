import numpy as np
import matplotlib.pyplot as plt


def plot_accuracy_rejection(data, hist_bins=4):
    """
    data: list of dicts with keys:
        - 'is_true_answer': bool
        - 'confidence': float in [0, 1]
    hist_bins: int, количество бинов для histogram
    """

    confidences = np.array([d['confidence'] for d in data])
    is_correct = np.array([d['is_true_answer'] for d in data])

    # thresholds по confidence (уникальные, отсортированные)
    thresholds = np.sort(np.unique(confidences))

    accuracies = []
    for t in thresholds:
        mask = confidences >= t
        if mask.sum() == 0:
            accuracies.append(np.nan)
        else:
            accuracies.append(is_correct[mask].mean())

    accuracies = np.array(accuracies)

    fig, ax1 = plt.subplots()

    # Accuracy–rejection curve
    ax1.plot(thresholds, accuracies, label='accuracy')
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("Accuracy (confidence ≥ threshold)")
    ax1.set_ylim(0, 1)

    # Histogram на второй оси
    ax2 = ax1.twinx()
    ax2.hist(
        confidences,
        bins=np.linspace(0, 1, hist_bins + 1),
        alpha=0.3,
        color="gray"
    )
    ax2.set_ylabel("Number of answers")

    plt.title("Accuracy–Rejection Curve for LabelProb\non 100 samples from HotpotQA (GPT-5-mini)")
    ax1.legend()
    plt.show()
    return fig
