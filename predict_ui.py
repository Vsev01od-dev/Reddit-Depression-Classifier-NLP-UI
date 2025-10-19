"""
Predict UI (KivyMD, pure-Python layout)
Ожидает модель-пайплайн в artifacts/model_nb.joblib и (опц.) artifacts/threshold.json.
"""

from pathlib import Path
from typing import Optional, Tuple
import json
import math
import joblib

from kivy.metrics import dp
from kivy.clock import mainthread
from kivy.uix.scrollview import ScrollView

from kivymd.app import MDApp
from kivymd.uix.boxlayout import MDBoxLayout
from kivymd.uix.label import MDLabel
from kivymd.uix.card import MDCard
from kivymd.uix.list import MDList, OneLineListItem
from kivymd.uix.textfield import MDTextField
from kivymd.uix.progressbar import MDProgressBar
from kivymd.uix.button import MDRaisedButton, MDRectangleFlatButton
from kivymd.uix.dialog import MDDialog

try:
    from kivymd.uix.snackbar import MDSnackbar as SnackBarClass
except Exception:
    from kivymd.uix.snackbar import Snackbar as SnackBarClass


class PredictorApp(MDApp):
    MODEL_PATH = Path("artifacts/model_nb.joblib")
    THRESHOLD_PATH = Path("artifacts/threshold.json")

    _model = None
    threshold: float = 0.5  # загрузим из threshold.json, если есть

    # UI refs
    root_box: MDBoxLayout
    input_text: MDTextField
    result_label: MDLabel
    prob_label: MDLabel
    prob_bar: MDProgressBar
    history_list: MDList
    thr_label: MDLabel  # покажем текущий порог

    def build(self):
        self.title = "Depression Classifier — Naive Bayes (KivyMD)"
        self.theme_cls.primary_palette = "Blue"
        self.theme_cls.theme_style = "Light"

        # Попробуем прочитать валидированный порог
        self.threshold = self._load_threshold(default=0.5)

        # Корневой вертикальный контейнер
        root = MDBoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))

        # Простой “хедер”
        header = MDLabel(
            text="Depression Classifier — Naive Bayes",
            halign="center",
            theme_text_color="Primary",
            font_style="H6",
            size_hint_y=None,
            height=dp(36),
        )
        root.add_widget(header)

        # Порог (для наглядности)
        self.thr_label = MDLabel(
            text=f"Порог классификации: {self.threshold:.3f}",
            theme_text_color="Secondary",
            size_hint_y=None,
            height=dp(22),
        )
        root.add_widget(self.thr_label)

        # Поле ввода
        self.input_text = MDTextField(
            hint_text="Введите текст (англ.)",
            mode="line",
            multiline=True,
            helper_text="Модель обучена на англоязычных комментариях Reddit",
            helper_text_mode="persistent",
            size_hint_y=None,
            height=dp(140),
        )
        root.add_widget(self.input_text)

        # Кнопки
        buttons_row = MDBoxLayout(orientation="horizontal", spacing=dp(8), size_hint_y=None, height=dp(44))
        btn_predict = MDRaisedButton(text="Предсказать", on_release=lambda *_: self.on_predict())
        btn_clear = MDRectangleFlatButton(text="Очистить", on_release=lambda *_: self.clear_input())
        buttons_row.add_widget(btn_predict)
        buttons_row.add_widget(btn_clear)
        root.add_widget(buttons_row)

        # Карточка с результатами
        self.result_card = MDCard(
            orientation="vertical",
            padding=dp(12),
            radius=[12, 12, 12, 12],
            elevation=2,
            size_hint_y=None,
        )

        self.result_label = MDLabel(
            text="Результат: —",
            theme_text_color="Primary",
            font_style="H6",
        )
        self.result_card.add_widget(self.result_label)

        self.result_card.add_widget(MDLabel(
            text="Вероятность класса 'депрессия' (1):",
            theme_text_color="Secondary",
            size_hint_y=None,
            height=dp(20),
        ))

        self.prob_bar = MDProgressBar(
            value=0, max=100, size_hint_y=None, height=dp(6)
        )
        self.result_card.add_widget(self.prob_bar)

        self.prob_label = MDLabel(
            text="0.0%",
            theme_text_color="Secondary",
            size_hint_y=None,
            height=dp(20),
        )
        self.result_card.add_widget(self.prob_label)

        # высота под контент
        self.result_card.height = dp(12) + self.result_label.texture_size[1] + dp(20) + dp(6) + dp(20) + dp(12) + dp(24)
        root.add_widget(self.result_card)

        # История
        hist_title = MDLabel(
            text="История запросов",
            theme_text_color="Secondary",
            size_hint_y=None,
            height=dp(22),
        )
        root.add_widget(hist_title)

        hist_card = MDCard(
            orientation="vertical",
            padding=dp(6),
            radius=[12, 12, 12, 12],
            elevation=1,
        )
        scroll = ScrollView()
        self.history_list = MDList()
        scroll.add_widget(self.history_list)
        hist_card.add_widget(scroll)
        root.add_widget(hist_card)

        self.root_box = root
        return root

    def _load_threshold(self, default: float = 0.5) -> float:
        if self.THRESHOLD_PATH.exists():
            try:
                data = json.loads(self.THRESHOLD_PATH.read_text(encoding="utf-8"))
                thr = float(data.get("threshold", default))
                return thr
            except Exception:
                return default
        return default

    def _snack(self, text: str):
        SnackBarClass(text=text).open()

    def toggle_theme_style(self, *args):
        self.theme_cls.theme_style = "Dark" if self.theme_cls.theme_style == "Light" else "Light"

    def clear_input(self):
        self.input_text.text = ""
        self._update_ui_text("Результат: —", 0.0)
        self._snack("Очищено")

    def _error_dialog(self, title: str, text: str):
        MDDialog(title=title, text=text, auto_dismiss=True).open()

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.MODEL_PATH.exists():
            self._error_dialog(
                "Модель не найдена",
                f"Ожидается файл: {self.MODEL_PATH.as_posix()}\n"
                "Сначала запусти обучающий скрипт (train_nb.py), чтобы сохранить artifacts/model_nb.joblib."
            )
            return None
        try:
            self._model = joblib.load(self.MODEL_PATH)
            return self._model
        except Exception as e:
            self._error_dialog("Ошибка загрузки модели", str(e))
            return None

    def _sigmoid(self, x: float) -> float:
        try:
            return 1.0 / (1.0 + math.exp(-float(x)))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    def _predict(self, text: str):
        #Возвращает (pred:int, prob:float) с учётом валидированного порога self.threshold
        model = self._load_model()
        if model is None or not text.strip():
            return None

        # вероятностная оценка класса 1
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba([text])[0, 1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function([text])[0])
            prob = self._sigmoid(score)
        else:
            # fallback (для NB не должен срабатывать)
            prob = float(model.predict([text])[0])

        # решаем класс по валидированному порогу, а не по 0.5
        pred = int(prob >= self.threshold)
        return pred, prob

    @mainthread
    def _update_ui_text(self, result_text: str, prob: float, original_text: str = ""):
        prob_percent = max(0.0, min(100.0, prob * 100.0))
        self.result_label.text = result_text
        self.prob_bar.value = prob_percent
        self.prob_label.text = f"{prob_percent:.1f}%"

        if original_text:
            short = (original_text[:120] + "…") if len(original_text) > 120 else original_text
            cls = "1" if "депрессия" in result_text else "0"
            self.history_list.add_widget(
                OneLineListItem(text=f"[{cls}] p={prob_percent:.1f}% (thr={self.threshold:.3f}) — {short}")
            )

    def on_predict(self):
        text = self.input_text.text
        out = self._predict(text)
        if out is None:
            self._snack("Введите текст и убедись, что модель сохранена")
            return
        pred, prob = out
        cls_text = "депрессия (1)" if pred == 1 else "нет депрессии (0)"
        self._update_ui_text(f"Результат: {cls_text}", prob, text)


if __name__ == "__main__":
    PredictorApp().run()
