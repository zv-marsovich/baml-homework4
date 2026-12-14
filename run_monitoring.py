"""
Практическое задание: система мониторинга ML-модели.
Шаги:
  1. Датасет credit-g (OpenML)
  2. Обучение CatBoost
  3. Симуляция дрифта: age + 5 лет, изменение распределения целевых классов
  4. Evidently -> обнаружение дрифта
  5. Fairness по sex
  6. Экспорт F1 в Prometheus + алерт (см. prometheus/alert_rules.yml)
"""
import os
import warnings
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from catboost import CatBoostClassifier
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from prometheus_client import Gauge, start_http_server, CollectorRegistry, generate_latest

warnings.filterwarnings("ignore")
np.random.seed(42)
os.makedirs("reports", exist_ok=True)

# ======================================================================
# ШАГ 1. Датасет
# ======================================================================
print("=" * 60)
print("ШАГ 1. Загрузка датасета credit-g")
print("=" * 60)

def load_credit_g():
    """Загрузка credit-g через sklearn, с кэшем в credit-g.csv.
    В датасете таргет — 'class' (good/bad), возраст — 'age',
    пол зашит в 'personal_status' (male mar / fem sing / ...).
    Нормализуем: таргет переименовываем в 'default', из 'personal_status'
    выводим колонку 'sex' (см. шаг 1 ниже).
    """
    cache = "credit-g.csv"
    if os.path.exists(cache):
        df = pd.read_csv(cache)
        if "default" in df.columns:  # наш нормализованный кэш
            print(f"Загружен из кэша {cache}: {df.shape}")
            return df
        os.remove(cache)  # кэш в чужом формате — перекачиваем
    from sklearn.datasets import fetch_openml
    data = fetch_openml("credit-g", as_frame=True, parser="auto")
    df = data.frame.copy()
    target = data.target.name  # 'class' (good/bad)
    # rename игнорирует отсутствующие колонки: в анонимной версии OpenML
    # (A1...A16) дополнительно переименовываем A1 -> age, A2 -> sex
    df = df.rename(columns={target: "default", "A1": "age", "A2": "sex"})
    df.to_csv(cache, index=False)
    print(f"Скачан с OpenML: {df.shape}, таргет '{target}' переименован в 'default'")
    return df

df = load_credit_g()

# таргет: good -> 1, bad -> 0 ('g'/'a'/'good' в зависимости от версии датасета)
y = df["default"].astype(str).str.lower().isin(["g", "a", "good"]).astype(int)
assert y.mean() > 0.01, f"Не удалось распознать таргет, уникальные значения: {df['default'].unique()[:10]}"
X = df.drop(columns=["default"])

# В credit-g нет колонки 'sex' — пол зашит в 'person_status'
# (male mar / male sing / fem div / fem mar / fem sing / others).
# Выводим 'sex', чтобы на шаге 5 считать fairness по полу.
status_col = next((c for c in ("personal_status", "person_status") if c in X.columns), None)
if "sex" not in X.columns and status_col:
    ps = X[status_col].astype(str).str.lower()
    X["sex"] = np.where(
        ps.str.startswith("male"), "male",
        np.where(ps.str.startswith("fem"), "female", "other")
    )
    print(f"Колонка 'sex' выведена из '{status_col}'")

# OpenML отдаёт категориальные колонки уже с dtype 'category' — учитываем оба типа
cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

# пропуски в категориальных признаках обозначены '?' -> drop
mask = X.notna().all(axis=1)
X, y = X[mask], y[mask]
X = X.reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Размер train: {X_train.shape}, test: {X_test.shape}")
print(f"Доля 'good' в train: {y_train.mean():.3f}")

# ======================================================================
# ШАГ 2. Обучение CatBoost
# ======================================================================
print("\n" + "=" * 60)
print("ШАГ 2. Обучение CatBoost")
print("=" * 60)

model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.1,
    depth=5,
    loss_function="Logloss",
    cat_features=cat_features,
    verbose=0,
    random_seed=42,
)
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

pred_test = model.predict(X_test)
f1_baseline = f1_score(y_test, pred_test)
print(f"Baseline F1 на тесте: {f1_baseline:.4f}")
print(f"Precision: {precision_score(y_test, pred_test):.4f}, "
      f"Recall: {recall_score(y_test, pred_test):.4f}")

# ======================================================================
# ШАГ 3. Симуляция дрифта
# ======================================================================
print("\n" + "=" * 60)
print("ШАГ 3. Симуляция дрифта")
print("=" * 60)

# --- 3a. Дрифт признаков: age + 5 лет ---
X_drifted = X_test.copy(deep=True)
X_drifted["age"] = X_drifted["age"] + 5
print(f"age: до {X_test['age'].mean():.1f} -> после {X_drifted['age'].mean():.1f}")

# --- 3b. Дрифт целевых классов: ухудшение популяции (concept drift) ---
# "Хороших" клиентов стало заметно МЕНЬШЕ (экономический спад, смена клиентской
# базы). Модель, обученная на старой популяции, продолжает предсказывать 'good'
# с прежней частотой -> precision и F1 падают.
y_drifted = y_test.copy()
flip_mask = (y_drifted == 1) & (np.random.rand(len(y_drifted)) < 0.6)
y_drifted[flip_mask] = 0
print(f"Доля 'good': до {y_test.mean():.3f} -> после {y_drifted.mean():.3f}")

# ======================================================================
# ШАГ 4. Evidently -> поиск дрифта
# ======================================================================
print("\n" + "=" * 60)
print("ШАГ 4. Evidently 0.7: отчёт о дрифте (Report + пресеты)")
print("=" * 60)

# Отчёт о дрифте признаков. В 0.7 report.run() возвращает Snapshot —
# именно у него вызываются save_html / load_dict.
drift_report = Report([DataDriftPreset()])
drift_snapshot = drift_report.run(
    reference_data=X_test,
    current_data=X_drifted,
)
drift_snapshot.save_html("reports/drift_report.html")
print("  -> reports/drift_report.html")

# Отчёт о качестве/составе данных (сдвиг распределения классов по target).
# В evidently 0.7.23 пресет качества называется DataSummaryPreset.
try:
    dq_report = Report([DataSummaryPreset()])
    dq_snapshot = dq_report.run(
        reference_data=X_test.assign(target=y_test),
        current_data=X_drifted.assign(target=y_drifted),
    )
    dq_snapshot.save_html("reports/quality_report.html")
    print("  -> reports/quality_report.html (сдвиг классов по target)")
except Exception as e:
    print(f"  (отчёт качества не собран: {type(e).__name__}: {e})")
    print(f"  сдвиг классов: доля 'good' {y_test.mean():.3f} -> {y_drifted.mean():.3f}")

# Таблица дрифта по признакам: ищем DatasetDriftMetric в результате отчёта
def _extract_drift_by_columns(snapshot):
    """Достаёт per-column дрифт из Snapshot evidently 0.7 в любом из известных
    форматов: DatasetDriftMetric.drift_by_columns либо список
    ColumnDriftMetric (по одному на колонку)."""
    # 1) словарь отчёта: Snapshot.load_dict() (0.7) или as_dict() (0.4-0.6)
    d = None
    for attr in ("dict", "load_dict", "as_dict"):
        fn = getattr(snapshot, attr, None)
        if callable(fn):
            try:
                d = fn()
                break
            except Exception:
                d = None
    if isinstance(d, dict):
        metrics = [m for m in d.get("metrics", []) if isinstance(m, dict)]
        print("  метрики отчёта:", sorted({str(m.get("metric")) for m in metrics}))
        # 1a) DatasetDriftMetric -> result.drift_by_columns
        for metric in metrics:
            if "DatasetDrift" in str(metric.get("metric", "")):
                res = metric.get("result") or {}
                if isinstance(res, dict):
                    for key in ("drift_by_columns", "column_drift", "columns"):
                        if key in res:
                            return res[key]
        # 1b) набор ColumnDriftMetric -> собираем словарь по колонкам
        by_col = {}
        for metric in metrics:
            if "ColumnDrift" in str(metric.get("metric", "")):
                res = metric.get("result") or {}
                col = res.get("column") or metric.get("column")
                if col is not None:
                    by_col[str(col)] = res
        if by_col:
            return by_col
    # 2) прямой доступ к списку метрик Snapshot (объекты MetricResult)
    try:
        for m in getattr(snapshot, "metrics", []):
            name = str(getattr(m, "metric", "") or getattr(m, "name", ""))
            if "drift" in name.lower():
                res = getattr(m, "result", None)
                if isinstance(res, dict):
                    if "drift_by_columns" in res:
                        return res["drift_by_columns"]
                    if "column" in res:
                        return {str(res["column"]): res}
    except Exception:
        pass
    return None

drift_by_columns = _extract_drift_by_columns(drift_snapshot)
if drift_by_columns:
    print(f"{'признак':<22} {'drifted':>8} {'score':>8}")
    for col, m in drift_by_columns.items():
        flag = m.get("drift_detected", False)
        score = m.get("drift_score", float("nan"))
        if not isinstance(score, (int, float)):
            score = float("nan")
        print(f"{col:<22} {'yes' if flag else 'no':>8} {score:>8.3f}")
else:
    print("  (не удалось извлечь per-column drift; детали в reports/drift_report.html)")

# ======================================================================
# ШАГ 5. Fairness по sex
# ======================================================================
print("\n" + "=" * 60)
print("ШАГ 5. Fairness по признаку 'sex'")
print("=" * 60)

from sklearn.metrics import confusion_matrix

def subgroup_metrics(y_true, y_pred, subgroup_mask):
    """TPR / FPR / доля отказов внутри подгруппы."""
    m = subgroup_mask.values if hasattr(subgroup_mask, "values") else subgroup_mask
    if m.sum() == 0:
        return None
    tn, fp, fn, tp = confusion_matrix(y_true[m], y_pred[m], labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")   # доля одобренных среди 'good'
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")   # доля одобренных среди 'bad'
    approval = (y_pred[m] == 1).mean()
    return {"tpr": tpr, "fpr": fpr, "approval_rate": approval, "n": int(m.sum())}

def fairness_report(data, y_true, y_pred, title):
    if "sex" not in data.columns:
        print(f"{title} колонка 'sex' не найдена — fairness пропущен")
        return None
    res = {}
    for sex in ["male", "female"]:
        res[sex] = subgroup_metrics(y_true, y_pred, data["sex"] == sex)
        if res[sex]:
            r = res[sex]
            print(f"{title} [{sex:>6}]  n={r['n']:<4} TPR={r['tpr']:.3f} "
                  f"FPR={r['fpr']:.3f} approval={r['approval_rate']:.3f}")
    if res.get("male") and res.get("female") and res["male"]["tpr"]:
        di = res["female"]["tpr"] / res["male"]["tpr"]
        print(f"{title} Disparate Impact (TPR_fem / TPR_male) = {di:.3f} "
              f"({'OK, >=0.8' if di >= 0.8 else 'НАРУШЕНИЕ (<0.8)'})")
    return res

fair_baseline = fairness_report(X_test, y_test, pred_test, "baseline:")

# fairness на drifted-данных (age+5 + сдвиг классов) — часто именно тут
# проявляется неравномерная по подгруппам деградация
pred_drifted = model.predict(X_drifted)
fair_drifted = fairness_report(X_drifted, y_drifted, pred_drifted, "drifted :")

# ======================================================================
# ШАГ 6. F1 -> Prometheus + алерт
# ======================================================================
print("\n" + "=" * 60)
print("ШАГ 6. Экспорт метрик в Prometheus")
print("=" * 60)

registry = CollectorRegistry()
# Смысл в мониторинге: model_f1_score = ТЕКУЩЕЕ production-качество модели
# (F1 на свежих/смещённых данных), baseline = эталон при обучении.
F1 = Gauge(
    "model_f1_score",
    "F1 score модели на текущих (production) данных",
    ["model"],
    registry=registry,
)
F1_BASELINE = Gauge(
    "model_f1_score_baseline",
    "F1 score модели на эталонных данных (при обучении)",
    ["model"],
    registry=registry,
)

f1_current = f1_score(y_drifted, pred_drifted)
F1.labels("catboost_credit_g").set(round(f1_current, 4))
F1_BASELINE.labels("catboost_credit_g").set(round(f1_baseline, 4))
print(f"model_f1_score{{model='catboost_credit_g'}} = {f1_current:.4f}   "
      f"(текущий production, на смещённых данных)")
print(f"model_f1_score_baseline{{model='catboost_credit_g'}} = {f1_baseline:.4f}   "
      f"(эталон при обучении)")

PORT = 8000
try:
    start_http_server(PORT, registry=registry)
except OSError as e:
    raise SystemExit(f"Порт {PORT} занят ({e}) — остановите предыдущий экземпляр "
                     f"скрипта (pkill -f run_monitoring.py) или смените PORT")
print(f"\nMetrics сервер запущен: http://localhost:{PORT}/metrics")
print("Пример вывода /metrics:")
for line in generate_latest(registry).decode().strip().splitlines()[-2:]:
    print(line)

print("\nДалее: запустите Prometheus с конфигами из папки prometheus/ "
      "(см. README). Алерты смотрят на model_f1_score (текущий production F1): "
      "LowF1Score при < 0.7, ModelF1Critical при < 0.5, F1DriftDetected при "
      "падении более чем на 15% от model_f1_score_baseline.")

# держим процесс живым, чтобы Prometheus мог скрейпить метрики
print("\nСкрипт работает — Ctrl+C для остановки.")
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("\nОстановлено.")
