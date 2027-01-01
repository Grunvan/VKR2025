# End-to-end-NLP-Project-Implementation


## Project Workflows

- constants
- config_enity
- artifact_enity
- components
- pipeline
- app.py


## How to run?
source C:/Users/grunv/anaconda3/etc/profile.d/conda.sh

conda activate

conda install seaborn
```bash
conda create -n hate python=3.8 -y
```

```bash
conda activate hate
```

```bash
pip install -r requirements.txt
```

```bash
python app.py
```


# Gcloud cli
https://dl.google.com/dl/cloudsdk/channels/rapid/GoogleCloudSDKInstaller.exe

```bash
gcloud init
```


## Deployment

1. Setting up circleCI
2. Switch on self hosted runner
3. Create Project
4. Configure EC2
5. config.yml
6. env variables
7.

## Тестирование и контроль качества

[![CI](https://github.com/Grunvan/VKR2025/actions/workflows/ci.yml/badge.svg)](https://github.com/Grunvan/VKR2025/actions/workflows/ci.yml)

ML-QA test layer for data validation, CheckList behavioral checks, inference API contracts, pipeline orchestration and Locust load smoke.

### Слои тестирования

- `unit` (`tests/test_core_utils.py`, `tests/test_preprocessing.py`, `tests/test_prediction_pipeline.py`): очистка текста, удаление стоп-слов, стемминг, ремаппинг классов, обработка исключений, логирование, GCS-синхронизация, порог классификации.
- `data` (`tests/test_data_validation.py`): проверка схем и типов `imbalanced_data.csv` и `raw_data.csv`, отсутствия пропусков, согласованности голосов разметчиков, баланса классов, дубликатов, длин текстов и отсутствия утечек между train/test после дедупликации.
- `model` (`tests/test_model_behavior.py`): поведенческие проверки модели в стиле CheckList (minimum functionality, invariance к регистру, пунктуации, URL, эмодзи, именам и опечаткам, directional-тесты при добавлении оскорблений), проверка калибровки вероятностей и регрессионный гейт по accuracy, precision, recall, F1 и ROC-AUC на фиксированном holdout-наборе.
- `api` (`tests/test_api.py`): контрактные тесты FastAPI (`/`, `/health`, `/predict`, `/predict/batch`, `/train`, OpenAPI), валидация входных данных (422), граничные случаи (длинные строки, кириллица, эмодзи, инъекционные строки) и контроль задержки p95.
- `pipeline` (`tests/test_training_pipeline.py`, `tests/test_model_evaluation.py`): распаковка данных, разбиение с дедупликацией, сравнение обученной и базовой моделей, оркестрация `TrainPipeline`.
- Нагрузочный smoke-тест (`load_tests/locustfile.py`): проверка `/health`, `/predict` и `/predict/batch` через Locust.

### Запуск локально

```bash
pip install -r requirements-dev.txt
python -c "import nltk; nltk.download('stopwords', quiet=True)"

# Полный прогон с покрытием и выгрузкой Allure
pytest --cov=hate --cov=app --cov-report=term-missing --alluredir=allure-results

# Отдельные слои
pytest -m unit
pytest -m data
pytest -m model
pytest -m api
pytest -m pipeline

# Линтер
ruff check app.py hate/components/data_transforamation.py hate/components/model_trainer.py hate/components/model_evaluation.py hate/configuration/gcloud_syncer.py hate/exception/ hate/logger/ hate/ml/baseline.py hate/pipeline/prediction_pipeline.py tests/ load_tests/
```

Запуск сервиса в офлайн-режиме (без GCS) и нагрузочный smoke:

```bash
VKR_OFFLINE_MODEL=1 uvicorn app:app --host 127.0.0.1 --port 8080
locust -f load_tests/locustfile.py --headless --host http://127.0.0.1:8080 -u 5 -r 5 -t 10s
```
