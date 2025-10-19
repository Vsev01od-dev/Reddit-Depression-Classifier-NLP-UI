import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

# ===================== CONFIG =====================
RANDOM_STATE = 42
DATA_PATH = "data/depression_dataset_reddit_cleaned.csv"
TEXT_COL = "clean_text"
TARGET_COL = "is_depression"  # 0/1

# TF-IDF настройки (сохраняем отрицания в стоп-словах)
STOP = sorted(set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never"})
TFIDF_KW = dict(
    lowercase=True,
    stop_words=STOP,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
)
tfidf = TfidfVectorizer(**TFIDF_KW)

# Тюнинг ComplementNB по alpha
ALPHAS = [0.1, 0.3, 0.5, 1.0, 2.0]

# Целевой precision для подбора порога
TARGET_PRECISION = 0.90

# Куда сохраняем артефакты
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
# ==================================================


# 1) Загрузка
df = pd.read_csv(DATA_PATH)
X = df[TEXT_COL].astype(str)
y = df[TARGET_COL].astype(int)

# 2) Hold-out сплит
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 3) Кандидатные пайплайны
tfidf = TfidfVectorizer(**TFIDF_KW)

# (a) MultinomialNB
pipe_mnb = Pipeline([("tfidf", tfidf), ("clf", MultinomialNB())])

# (b) ComplementNB (с тюнингом alpha)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
best_alpha, best_alpha_f1 = None, -1.0
for a in ALPHAS:
    pipe = Pipeline([("tfidf", tfidf), ("clf", ComplementNB(alpha=a))])
    f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1", n_jobs=-1).mean()
    if f1 > best_alpha_f1:
        best_alpha_f1 = f1
        best_alpha = a

pipe_cnb = Pipeline([("tfidf", tfidf), ("clf", ComplementNB(alpha=best_alpha))])

pipelines = {
    f"tfidf+MultinomialNB": pipe_mnb,
    f"tfidf+ComplementNB(alpha={best_alpha})": pipe_cnb,
}

# 4) Кросс-валидация сводная
scoring = {"f1": "f1", "precision": "precision", "recall": "recall", "accuracy": "accuracy"}
results = []
for name, pipe in pipelines.items():
    scores = cross_validate(pipe, X_tr, y_tr, scoring=scoring, cv=cv, n_jobs=-1)
    row = {"model": name}
    row.update({k: float(np.asarray(scores[f"test_{k}"]).mean()) for k in scoring})
    results.append(row)

# 5) Выбираем лучшую по F1 и обучаем на train
best = max(results, key=lambda d: d["f1"])
best_name = best["model"]
best_pipe = pipelines[best_name].fit(X_tr, y_tr)

# 6) Подбор рабочего порога на валидации из train
X_tr2, X_va, y_tr2, y_va = train_test_split(
    X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=RANDOM_STATE
)
best_pipe_thr = pipelines[best_name].fit(X_tr2, y_tr2)

def get_scores(pipe, texts):
    # получаем «оценку принадлежности к классу 1» в [0,1]
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)[:, 1]
    elif hasattr(pipe, "decision_function"):
        # приведём к [0,1] через сигмоиду
        from scipy.special import expit
        return expit(pipe.decision_function(texts))
    else:
        # бинарный фоллбек
        return pipe.predict(texts).astype(float)

va_scores = get_scores(best_pipe_thr, X_va)
prec, rec, thr = precision_recall_curve(y_va, va_scores)

# Правило: сначала пытаемся достичь целевого precision, иначе берём максимум F1
chosen_thr = 0.5
mask = prec[:-1] >= TARGET_PRECISION  # последний элемент prec всегда 1.0
if np.any(mask):
    idx = np.argmax(mask)  # первый порог, где prec >= TARGET_PRECISION
    chosen_thr = float(thr[idx])
else:
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f1s[:-1]).item())
    chosen_thr = float(thr[best_idx])

# 7) Финальная проверка на отложенной тестовой выборке
#    (класс считаем по подобранному порогу)
te_scores = get_scores(best_pipe, X_te)
y_pred_thr = (te_scores >= chosen_thr).astype(int)

report = classification_report(y_te, y_pred_thr, digits=4, output_dict=True)
cm = confusion_matrix(y_te, y_pred_thr).tolist()

# 8) Сохраняем модель, метрики, порог, CV-таблицу и топ-термы класса 1
joblib.dump(best_pipe, ARTIFACTS_DIR / "model_nb.joblib", compress=3)

with open(ARTIFACTS_DIR / "cv_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

with open(ARTIFACTS_DIR / "test_report.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "best_model": best_name,
            "chosen_threshold": chosen_thr,
            "target_precision": TARGET_PRECISION,
            "classification_report": report,
            "confusion_matrix": cm,
        },
        f,
        indent=2,
    )

with open(ARTIFACTS_DIR / "threshold.json", "w", encoding="utf-8") as f:
    json.dump({"threshold": chosen_thr, "target_precision": TARGET_PRECISION}, f, indent=2)

# Топ токены класса 1 (для отчёта/отладки)
try:
    tfidf_fitted = best_pipe.named_steps["tfidf"]
    clf = best_pipe.named_steps[list(best_pipe.named_steps.keys())[-1]]
    if hasattr(clf, "feature_log_prob_"):
        vocab = np.array(tfidf_fitted.get_feature_names_out())
        logprob = clf.feature_log_prob_[1]  # класс 1
        top_idx = np.argsort(logprob)[-50:]
        top_tokens = vocab[top_idx].tolist()
        with open(ARTIFACTS_DIR / "top_tokens_class1.json", "w", encoding="utf-8") as f:
            json.dump({"top_tokens_class1": top_tokens}, f, indent=2)
except Exception:
    # для Multinomial/ComplementNB это есть; если другая модель — просто пропускаем
    pass

# 9) Консольный вывод
print("Best (CV):", best)
print("Chosen threshold:", round(chosen_thr, 4))
print("Test macro F1 (with threshold):", round(report["macro avg"]["f1-score"], 4))
print("Saved:", str((ARTIFACTS_DIR / "model_nb.joblib").resolve()))
