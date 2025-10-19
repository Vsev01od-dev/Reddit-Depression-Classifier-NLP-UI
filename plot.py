import json, joblib, numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.metrics import (RocCurveDisplay, PrecisionRecallDisplay,
                             ConfusionMatrixDisplay, roc_curve, auc,
                             precision_recall_curve, confusion_matrix)

RANDOM_STATE = 42
DATA_PATH = "data/depression_dataset_reddit_cleaned.csv"
TEXT_COL = "clean_text"
TARGET_COL = "is_depression"

df = pd.read_csv(DATA_PATH)
X = df[TEXT_COL].astype(str)
y = df[TARGET_COL].astype(int)

model_path = Path("artifacts/model_nb.joblib")
thr_path = Path("artifacts/threshold.json")

pipe = joblib.load(model_path)

# читаем валидированный порог
threshold = 0.5
if thr_path.exists():
    try:
        threshold = float(json.loads(thr_path.read_text(encoding="utf-8"))["threshold"])
    except Exception:
        pass

# 1) Learning curve
train_sizes, train_scores, val_scores = learning_curve(
    pipe, X, y,
    cv=5, scoring="f1", n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 8),
    shuffle=True, random_state=RANDOM_STATE
)
train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)

plt.figure()
plt.plot(train_sizes, train_mean, marker="o", label="Train F1")
plt.plot(train_sizes, val_mean, marker="o", label="CV F1")
plt.title("Learning Curve (Naive Bayes + TF-IDF)")
plt.xlabel("Train size")
plt.ylabel("F1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("artifacts/learning_curve.png", dpi=160)

# 2) ROC/PR и Confusion matrix (CV blend)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
probas_all, y_all, preds_all = [], [], []

for tr, te in cv.split(X, y):
    X_tr, X_te = X.iloc[tr], X.iloc[te]
    y_tr, y_te = y.iloc[tr], y.iloc[te]
    # клонируем и обучаем заново (чтоб не грузить с диска)
    m = joblib.load(model_path)
    m.fit(X_tr, y_tr)
    if hasattr(m, "predict_proba"):
        prob = m.predict_proba(X_te)[:, 1]
    else:
        from scipy.special import expit
        prob = expit(m.decision_function(X_te))
    prd = (prob >= threshold).astype(int)
    probas_all.append(prob)
    preds_all.append(prd)
    y_all.append(y_te.values)

y_all = np.concatenate(y_all)
preds_all = np.concatenate(preds_all)
probas_all = np.concatenate(probas_all)

# ROC
fpr, tpr, _ = roc_curve(y_all, probas_all)
roc_auc = auc(fpr, tpr)
plt.figure()
RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc).plot()
plt.title(f"ROC (AUC={roc_auc:.3f})")
plt.tight_layout()
plt.savefig("artifacts/roc.png", dpi=160)

# PR
prec, rec, thr = precision_recall_curve(y_all, probas_all)
plt.figure()
PrecisionRecallDisplay(precision=prec, recall=rec).plot()
plt.title("Precision-Recall")
plt.tight_layout()
plt.savefig("artifacts/pr.png", dpi=160)

# Confusion Matrix (по CV-предсказаниям с валидированным порогом)
cm = confusion_matrix(y_all, preds_all)
plt.figure()
ConfusionMatrixDisplay(cm).plot(values_format="d")
plt.title(f"Confusion Matrix (CV blended, thr={threshold:.3f})")
plt.tight_layout()
plt.savefig("artifacts/confusion_matrix.png", dpi=160)

print("Saved plots in artifacts/")

