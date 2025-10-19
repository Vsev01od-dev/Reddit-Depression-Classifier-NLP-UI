# Reddit Depression Bayes

Классический NLP-бейзлайн **без нейросетей**: TF-IDF + Naive Bayes (ComplementNB) для бинарной классификации депрессии по англоязычным комментариям Reddit.  
Есть обучение с честной валидацией, подбор порога, метрики/графики, CLI и настольный GUI на KivyMD.

> ⚠️ Дисклеймер: инструмент исследовательский, **не** медицинский!

---

## Скриншот UI

![Окно программы](docs/screen1.png)

---

## Структура репозитория

data/ — датасет (CSV)
artifacts/ — обученные модели, порог, метрики, графики (оставляем в репозитории)
docs/ui_screenshot.png — скриншот UI
train.py (или main.py) — обучение + подбор порога
plot.py — графики (learning curve, ROC, PR, CM)
predict.py — CLI-инференс (файл/строки)
predict_ui.py — GUI-инференс (KivyMD)
requirements.txt — зависимости
.gitignore — игнор для мусора/IDE
README.md — этот файл

---

## Установка

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

---

## Отказ от ответственности

Модель демонстрационная. Нельзя использовать для постановки диагнозов и любых клинических решений.