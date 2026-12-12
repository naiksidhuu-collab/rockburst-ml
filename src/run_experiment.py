"""Rockburst risk classification with repeated stratified CV. Usage: python src/run_experiment.py <csv>"""
import sys, pathlib, datetime
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.inspection import permutation_importance
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from config import COLUMNS, FEATURE_NAMES, CLASS_ORDER, SEED

csv = pathlib.Path(sys.argv[1]); out = pathlib.Path(__file__).resolve().parents[1] / "results"; out.mkdir(exist_ok=True)
df = pd.read_csv(csv, keep_default_na=False, na_values=[""])  # keep the label "None" as text
X = df[COLUMNS["features"]].astype(float); y = df[COLUMNS["label"]].astype(str).str.strip().str.capitalize()
labels = [c for c in CLASS_ORDER if c in set(y)] or sorted(y.unique())
log = [f"run {datetime.datetime.now().isoformat(timespec='seconds')} file={csv.name} n={len(df)}",
       "class counts: " + y.value_counts().to_dict().__repr__()]

models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
    "random_forest": RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED),
    "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    "svm_rbf": make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=SEED)),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
rows = []
for name, m in models.items():
    s = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "balanced_accuracy", "f1_macro"])
    rows.append({"model": name, **{f"{k[5:]}_{f}": getattr(np, f)(v) for k, v in s.items() if k.startswith("test_") for f in ("mean", "std")}})
    pred = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=labels), display_labels=labels).plot(cmap="Blues")
    plt.title(f"{name} (5-fold out-of-fold predictions)"); plt.tight_layout(); plt.savefig(out / f"confusion_{name}.png", dpi=150); plt.close()
res = pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False).round(3)
res.to_csv(out / "metrics.csv", index=False); log.append(res.to_string(index=False))

best = res.iloc[0]["model"]; bm = models[best].fit(X, y)
pi = permutation_importance(bm, X, y, scoring="f1_macro", n_repeats=50, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=[FEATURE_NAMES.get(c, c) for c in X.columns]).sort_values()
imp.plot.barh(); plt.xlabel("Drop in macro-F1 when shuffled"); plt.title(f"Permutation importance ({best}, fitted on all data)")
plt.tight_layout(); plt.savefig(out / "importance.png", dpi=150); plt.close()
log.append(f"best model by macro-F1: {best}\nimportance:\n{imp.sort_values(ascending=False).round(3).to_string()}")
(out / "run_log.txt").write_text("\n\n".join(log)); print("\n\n".join(log))
