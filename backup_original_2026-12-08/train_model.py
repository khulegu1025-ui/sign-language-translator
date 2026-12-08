import os
import sys
import pickle
from collections import Counter

import numpy as np
import joblib
import matplotlib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(__file__))
from utils import DATA_DIR, MODEL_DIR

DATA_FILE    = os.path.join(DATA_DIR, 'dataset.pkl')
MODEL_FILE   = os.path.join(MODEL_DIR, 'sign_model.pkl')
REPORT_FILE  = os.path.join(MODEL_DIR, 'training_report.txt')
CM_FILE      = os.path.join(MODEL_DIR, 'confusion_matrix.png')
TEST_SIZE    = 0.20
RANDOM_STATE = 42

RF_N_ESTIMATORS = 200
RF_MAX_DEPTH    = None 

SVM_C      = 10
SVM_GAMMA  = 'scale'


def load_dataset(path: str):
    if not os.path.exists(path):
        sys.exit(
            f"[ERROR] Dataset not found: {path}\n"
            "        Run collect_data.py first."
        )

    with open(path, 'rb') as fh:
        d = pickle.load(fh)

    X = np.array(d['data'],   dtype=np.float32)
    y = np.array(d['labels'], dtype=str)

    if len(X) == 0:
        sys.exit("[ERROR] Dataset is empty. Run collect_data.py first.")

    if X.shape[1] != 73:
        sys.exit(
            f"[ERROR] Expected 73 features per sample, got {X.shape[1]}.\n"
            "        Re-collect data with the current version of utils.py."
        )

    return X, y


def print_class_distribution(y):
    counts = Counter(y)
    print("\n── Class distribution " + "─" * 40)
    for cls in sorted(counts):
        bar = '#' * (counts[cls] // 5)
        print(f"  {cls}: {counts[cls]:4d}  {bar}")
    print()
    classes_with_few = [c for c, n in counts.items() if n < 10]
    if classes_with_few:
        print(f"  [WARN] Low sample count (<10) for: {classes_with_few}")
        print("         These classes may have poor accuracy.\n")


def train_model(name: str, clf, X_tr, y_tr, X_te, y_te):
    print(f"  Training {name}...", end=' ', flush=True)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    acc   = accuracy_score(y_te, preds)
    print(f"Test accuracy: {acc * 100:.2f}%")
    return acc, clf, preds


def save_confusion_matrix(cm, labels, path: str):
    fig, ax = plt.subplots(figsize=(max(10, len(labels)), max(8, len(labels))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(
        ax=ax,
        cmap='Blues',
        colorbar=True,
        xticks_rotation=45,
    )
    ax.set_title('Confusion Matrix — ASL Sign Language Classifier', fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Confusion matrix saved  →  {path}")


def save_report(text: str, path: str):
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(f"  Training report saved   →  {path}")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 55)
    print("  ASL Sign Language Translator  –  Model Training")
    print("=" * 55)

    print("\nLoading dataset...")
    X, y = load_dataset(DATA_FILE)
    print(f"  Samples  : {len(X)}")
    print(f"  Features : {X.shape[1]}")
    print(f"  Classes  : {sorted(set(y))}")
    print_class_distribution(y)

    class_counts = Counter(y)
    valid_mask   = np.array([class_counts[label] >= 2 for label in y])
    X_valid, y_valid = X[valid_mask], y[valid_mask]

    removed = [c for c, n in class_counts.items() if n < 2]
    if removed:
        print(f"  [WARN] Removed classes with <2 samples: {removed}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_valid, y_valid,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_valid,
    )
    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}\n")

    rf  = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    svm = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True,
        random_state=RANDOM_STATE,
    )
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('svm', svm)],
        voting='soft',
    )
    candidates = {
        'RF + SVM Ensemble': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    ensemble),
        ]),
        # Keep SVM solo as fallback comparison
        'SVM (RBF kernel)': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', C=SVM_C, gamma=SVM_GAMMA,
                        probability=True, random_state=RANDOM_STATE)),
        ]),
    }

    print("── Training classifiers " + "─" * 32)
    results = {}
    for name, clf in candidates.items():
        acc, fitted_clf, preds = train_model(
            name, clf, X_train, y_train, X_test, y_test
        )
        results[name] = (acc, fitted_clf, preds)

    best_name = max(results, key=lambda k: results[k][0])
    best_acc, best_clf, best_preds = results[best_name]
    print(f"\n  Best model: {best_name}  ({best_acc * 100:.2f}%)")

    sorted_classes = sorted(set(y_valid))
    report_str = classification_report(y_test, best_preds,
                                       target_names=sorted_classes,
                                       zero_division=0)
    print("\n── Classification Report " + "─" * 30)
    print(report_str)

    print("── Cross-Validation (5-fold) " + "─" * 26)
    print("  Running... (this may take a minute)")
    cv_scores = cross_val_score(
        best_clf, X_valid, y_valid,
        cv=5, scoring='accuracy', n_jobs=-1
    )
    cv_mean = cv_scores.mean()
    cv_std  = cv_scores.std()
    print(f"  Fold scores : {['%.2f' % s for s in cv_scores]}")
    print(f"  Mean ± Std  : {cv_mean*100:.2f}% ± {cv_std*100:.2f}%\n")

    print("── Saving outputs " + "─" * 37)
    try:
        cm = confusion_matrix(y_test, best_preds, labels=sorted_classes)
        save_confusion_matrix(cm, sorted_classes, CM_FILE)
    except Exception as exc:
        print(f"  [WARN] Could not save confusion matrix: {exc}")

    report_content = (
        f"ASL Sign Language Translator — Training Report\n"
        f"{'='*55}\n\n"
        f"Best model       : {best_name}\n"
        f"Test accuracy    : {best_acc*100:.2f}%\n"
        f"CV mean ± std    : {cv_mean*100:.2f}% ± {cv_std*100:.2f}%\n"
        f"Training samples : {len(X_train)}\n"
        f"Test samples     : {len(X_test)}\n"
        f"Classes          : {sorted_classes}\n\n"
        f"Classification Report:\n{report_str}\n"
    )
    try:
        save_report(report_content, REPORT_FILE)
    except Exception as exc:
        print(f"  [WARN] Could not save report: {exc}")

    joblib.dump(best_clf, MODEL_FILE)
    print(f"  Model saved             →  {MODEL_FILE}")
    print(f"\n{'='*55}")
    print(f"  Training complete!  Accuracy: {best_acc*100:.2f}%")
    print(f"  Run  app.py  to start the live translator.")
    print(f"{'='*55}\n")


if __name__ == '__main__':
    main()