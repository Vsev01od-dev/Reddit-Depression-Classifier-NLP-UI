REDDIT DEPRESSION BAYES
========================

Коротко
-------
Классический NLP-пайплайн без нейросетей: TF-IDF + Naive Bayes (ComplementNB).
Проект решает бинарную классификацию по англоязычным комментариям Reddit (депрессия: 0/1).
Есть:
- обучение с честной валидацией,
- подбор порога классификации,
- сохранение модели и метрик,
- графики (learning curve, ROC, PR, confusion matrix),
- CLI-предикт,
- настольный GUI на KivyMD.

Важно: это исследовательский инструмент, НЕ медицинский!

Структура
---------
data/                      — датасет (CSV)
artifacts/                 — обученные модели, порог, метрики, графики
docs/ui_screenshot.png     — скриншот UI
main.py                    — обучение + подбор порога
plot.py                    — графики (learning curve, ROC, PR, CM)
predict.py                 — CLI-инференс (файл/строки)
predict_ui.py              — GUI-инференс (KivyMD)
requirements.txt           — зависимости
README.txt                 — этот файл

Установка
---------
1) Python 3.10–3.11 (рекомендуется виртуальное окружение):

   python -m venv .venv
   .\.venv\Scripts\activate         # Windows
   # source .venv/bin/activate      # Linux/Mac

2) Установить зависимости:

   python -m pip install --upgrade pip
   pip install -r requirements.txt

   # Если на Windows увидите проблемы от PIL, это уже решено фиксацией Pillow==9.5.0.
   # При необходимости дополнительно можно указать:
   # set KIVY_TEXT=sdl2

Данные
------
Положите CSV с полями:
- clean_text       — текст
- is_depression    — метка (0/1)
в директорию: data/depression_dataset_reddit_cleaned.csv

Обучение
--------
Запустите:

   python train.py

Скрипт:
- делит выборку (stratified hold-out 80/20),
- сравнивает MultinomialNB и ComplementNB (тюнинг alpha),
- сохраняет лучшую модель в artifacts/model_nb.joblib,
- подбирает порог классификации по валидации (по целевой Precision),
- сохраняет порог в artifacts/threshold.json,
- сохраняет отчёт метрик и топ-токены класса 1.

Пример вывода:
   Best (CV): tfidf+ComplementNB(alpha=0.1)
   Chosen threshold: 0.6049
   Test macro F1 (with threshold): 0.9133

Графики
-------
   python plot.py

Сгенерируются:
- artifacts/learning_curve.png
- artifacts/roc.png
- artifacts/pr.png
- artifacts/confusion_matrix.png

Инференс (CLI)
--------------
Вариант 1: одна строка из аргумента файла (txt):

   echo This is a sample text > sample.txt
   python predict.py sample.txt

Вариант 2: CSV/TSV с колонкой text/clean_text/comment:

   python predict.py examples.csv

Вариант 3: stdin:

   echo "I feel empty and hopeless" | python predict.py

Вывод — JSON с полями: text, proba (вероятность класса 1), pred (с учётом threshold.json).

GUI (KivyMD)
------------
   python predict_ui.py

Откроется окно:
- поле ввода текста,
- кнопка "Предсказать",
- результат (класс + вероятность),
- история запросов,
- отображается текущий порог (из artifacts/threshold.json).

Если интерфейс не отображается или шрифт падает на Windows:
- убедитесь, что установлены зависимости kivy_deps.sdl2 и glew (они в requirements.txt),
- Pillow останется 9.5.0 (иначе Kivy PIL-текст может падать).

Порог классификации (threshold)
-------------------------------
Порог — граница, по которой вероятность p \in [0,1] переводится в метку 0/1:
- p >= threshold → 1, иначе → 0.
По умолчанию 0.5, но мы подбираем его на валидации (например, под целевой Precision).
Текущее значение хранится в artifacts/threshold.json и используется CLI и UI.

Чтобы вручную поменять порог, отредактируйте artifacts/threshold.json, например:
{
  "threshold": 0.60,
  "target_precision": "manual_override"
}


Отказ от ответственности
------------------------
Модель демонстрационная. Нельзя использовать для постановки диагнозов и любых клинических решений.
