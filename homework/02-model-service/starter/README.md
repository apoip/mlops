
# HW02 — Одна модель, два интерфейса: Docker и gRPC

## Описание проекта

Реализован сервис генерации описаний изображений на английском языке на основе модели SmolVLM-256M-Instruct.

Сервис поддерживает два интерфейса:

- HTTP — FastAPI, JSON, Base64.
- gRPC — Protocol Buffers, передача исходных байтов изображения.

Оба сервиса запускаются из одного Docker-образа в отдельных контейнерах и используют общую логику валидации и генерации.

## Окружение

- Windows, WSL2, Ubuntu 24.04.
- Docker Engine 28.0.4.
- Python 3.13.12.

## Подготовка и тестирование

Из корня репозитория:

```bash
cd homework/02-model-service/starter

bash run_tools.sh python download_model.py

bash run_tools.sh pytest -q tests/test_given.py

bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto

bash run_tools.sh pytest -q
```

Результат проверки модели:

```text
Model download OK; all SHA-256 match
```

Результат начальных тестов:

```text
9 passed in 16.73s
```

Результат полного набора тестов:

```text
28 passed, 1 warning in 11.78s
```

Предупреждение связано с использованием httpx в Starlette TestClient и не влияет на прохождение тестов.

## Дополнительные тесты

В файле tests/test_student.py реализованы два теста:

- test_exact_pixel_limit — проверяет принятие PNG-изображения размером 1024 × 1024 пикселей. Обнаруживает ошибочное отклонение изображения на допустимой границе.
- test_unsupported_bmp_format — проверяет отклонение корректного BMP-изображения. Обнаруживает отсутствие проверки допустимого формата изображения.

## Сборка Docker-образа

```bash
docker build -t hw2:model .
docker volume create hw2-logs
```

Образ успешно собран.
Размер образа — 1.71 GB.
Время сборки — 188.8 секунды.

## Запуск сервисов

HTTP:

```bash
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http
```

gRPC:

```bash
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc
```

Проверка готовности:

```bash
curl http://127.0.0.1:8000/health
docker logs hw2-grpc
```

## Интеграционное тестирование

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 \
  --grpc hw2-grpc:50051 \
  --report state/responses.json
```

Полученный результат:

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

Для всех четырёх запросов подтверждено совпадение описаний, версии модели и SHA-256 изображения при прямом вызове Python, через HTTP и gRPC.

Идентификаторы сетевых запросов уникальны.

Версия модели:

`smolvlm-256m-7e3e67edbbed-caption-v1`

## Проверка защиты весов модели

```bash
docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'
```

Полученная ошибка:

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```

Каталог модели подключён через read-only bind mount, что предотвращает изменение файлов модели из контейнера.

## Проверка общего журнала

```bash
cat state/responses.json
docker exec hw2-http cat /logs/requests.jsonl
```

В журнале HTTP-контейнера обнаружена запись gRPC-запроса:

```json
{
  "time": 1796206162.3442712,
  "protocol": "grpc",
  "max_new_tokens": 24,
  "caption": "In this image we can see two cats on the couch.",
  "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1",
  "request_id": "a0723cda84b24267b34896f36e8eae6d",
  "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"
}
```

## Проверка сохранности журнала

Оба контейнера были удалены:

```bash
docker rm -f hw2-http hw2-grpc
```

HTTP-контейнер был создан повторно с использованием того же тома:

```bash
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http
```

Проверка сохранённой записи:

```bash
docker exec hw2-http cat /logs/requests.jsonl | \
  grep a0723cda84b24267b34896f36e8eae6d
```

Полученная запись:

```json
{
  "time": 1796206162.3442712,
  "protocol": "grpc",
  "max_new_tokens": 24,
  "caption": "In this image we can see two cats on the couch.",
  "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1",
  "request_id": "a0723cda84b24267b34896f36e8eae6d",
  "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"
}
```

Запись полностью сохранилась после удаления и повторного создания контейнера.

Очистка:

```bash
docker rm -f hw2-http
```

## Проверка запуска без весов

```bash
empty_dir=$(mktemp -d)

docker run --rm \
  --mount type=bind,source="$empty_dir",target=/models,readonly \
  hw2:model http
```

Полученный результат:

```text
FileNotFoundError: Model files missing in /models
ERROR: Application startup failed. Exiting.
```

Сервис корректно завершает работу при отсутствии необходимых файлов модели.

## Особенности реализации

В HTTP изображение передаётся строкой Base64, в gRPC — непосредственно байтами.

После декодирования HTTP-запроса оба интерфейса используют общий CaptionInput и ModelRunner.

Отсутствующее поле max_new_tokens приводит к использованию значения по умолчанию — 24. Явно переданный ноль является недопустимым значением.

В gRPC различие обеспечивается optional-полями и методом HasField.

Веса модели хранятся вне Docker-образа и подключаются только для чтения.

Журнал хранится в именованном Docker volume, доступном обоим контейнерам.

## Результаты

- Все 28 тестов успешно пройдены.
- HTTP и gRPC возвращают одинаковые результаты.
- Некорректные запросы отклоняются.
- Веса модели защищены от записи.
- Общий журнал сохраняется после удаления контейнеров.
- Запуск сервиса без весов модели невозможен.
