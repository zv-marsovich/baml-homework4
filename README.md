# Практическое задание: система мониторинга ML-модели (credit-g)

Полный конвейер: данные → CatBoost → симуляция дрифта → evidently 0.7 → fairness по `sex` → F1 в Prometheus + алерты.

## Установка

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск сценария (шаги 1–6)

```bash
python run_monitoring.py
```

Скрипт:
1. **Датасет** — `sklearn.datasets.fetch_openml("credit-g")` (кэшируется в `credit-g.csv`, при отсутствии скачивается автоматически). Таргет `class` (good/bad) нормализуется в `default`; пол выводится из `personal_status` в колонку `sex` (в credit-g отдельной колонки `sex` нет).
2. **Модель** — `CatBoostClassifier` (300 итераций, Logloss, early stopping). Baseline F1 на тесте = **0.8430**.
3. **Дрифт** — два канала:
   - covariate shift: `age + 5` (36.3 → 41.3);
   - concept drift: 60% «хороших» клиентов становятся «плохими» → доля `good` падает с ~0.70 до ~0.28, текущий F1 модели деградирует.
4. **Evidently 0.7** — `Report([DataDriftPreset()])` и `Report([DataSummaryPreset()])` (новый API: `run()` возвращает Snapshot, у него `save_html`):
   - HTML-отчёты: `reports/drift_report.html` (у `age` — drift detected), `reports/quality_report.html` (сдвиг распределения target);
   - в терминале — таблица drifted/score по признакам.
5. **Fairness по `sex`** — TPR / FPR / approval rate для male/female на baseline и drifted-данных + Disparate Impact (порог 0.8, rule of 80%).
6. **Prometheus** — метрики `model_f1_score` (текущий production F1 на смещённых данных) и `model_f1_score_baseline` (эталон при обучении) отдаются на `http://localhost:8000/metrics`.

## Запуск Prometheus и алертов

```bash
# установка (один раз)
sudo apt install prometheus

# копирование наших конфигов и запуск сервиса
sudo cp prometheus/*.yml /etc/prometheus/
sudo systemctl restart prometheus
```

Альтернативы:
- **ручной запуск без прав root** (если сервисный `/var/lib/prometheus` недоступен):
  ```bash
  prometheus --config.file=prometheus/prometheus.yml \
    --storage.tsdb.path=./prometheus-data \
    --query.log-file=./prometheus-queries.active
  ```
- **Docker**:
  ```bash
  docker run -p 9090:9090 -v $(pwd)/prometheus:/etc/prometheus \
    prom/prometheus --config.file=/etc/prometheus/prometheus.yml
  ```

Проверить:
- **Status → Targets**: target `credit-model` (localhost:8000) — **UP**;
- **Graph**: `model_f1_score` и `model_f1_score_baseline` — две линии (0.8430 и 0.4563);
- **Alerts**: после симуляции дрифта сработают:
  - `LowF1Score` — F1 < 0.70 (pending → firing через 5 мин);
  - `ModelF1Critical` — F1 < 0.50 (firing через 2 мин, если F1 упал так низко);
  - `F1DriftDetected` — F1 упал более чем на 15% от `model_f1_score_baseline` (firing через 10 мин), выражение:
    ```promql
    model_f1_score{model="catboost_credit_g"}
      < model_f1_score_baseline{model="catboost_credit_g"} * 0.85
    ```

Скрипт `run_monitoring.py` работает постоянно (цикл сна), чтобы Prometheus успевал скрейпить; остановка — `Ctrl+C`.

## Как «поднять» алерт вручную (если дрифт не дал такого падения)

Вставьте в конце `run_monitoring.py` перед `start_http_server`:
```python
F1.labels("catboost_credit_g").set(0.55)   # < 0.7 → LowF1Score
```

## Структура

```
credit_monitoring/
├── requirements.txt
├── run_monitoring.py      # шаги 1–6
├── reports/               # HTML-отчёты evidently (создаются при запуске)
└── prometheus/
    ├── prometheus.yml
    └── alert_rules.yml    # LowF1Score, ModelF1Critical, F1DriftDetected
```

