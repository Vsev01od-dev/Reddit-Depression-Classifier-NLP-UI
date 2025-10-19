import sys, json, joblib, pandas as pd
from pathlib import Path

MODEL_PATH = Path("artifacts/model_nb.joblib")
THR_PATH = Path("artifacts/threshold.json")

def main():
    model = joblib.load(MODEL_PATH)

    # читаем порог (если есть)
    threshold = 0.5
    if THR_PATH.exists():
        try:
            threshold = float(json.loads(THR_PATH.read_text(encoding="utf-8"))["threshold"])
        except Exception:
            pass

    if len(sys.argv) > 1:
        inp = Path(sys.argv[1])
        if inp.suffix.lower() in [".csv", ".tsv"]:
            sep = "," if inp.suffix.lower()==".csv" else "\t"
            df = pd.read_csv(inp, sep=sep)
            col = [c for c in df.columns if c.lower() in ("text","clean_text","comment")]
            if not col: raise SystemExit("Нужен столбец text/clean_text/comment.")
            texts = df[col[0]].astype(str).tolist()
        else:
            texts = [inp.read_text(encoding="utf-8")]
    else:
        texts = [line.strip() for line in sys.stdin if line.strip()]

    # вероятность класса 1
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(texts)[:, 1]
    elif hasattr(model, "decision_function"):
        import numpy as np
        from scipy.special import expit
        scores = expit(model.decision_function(texts))
    else:
        scores = model.predict(texts).astype(float)

    preds = (scores >= threshold).astype(int).tolist()
    out = []
    for t, p, pr in zip(texts, preds, scores):
        out.append({"text": t, "pred": int(p), "proba": float(pr), "threshold": threshold})
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
