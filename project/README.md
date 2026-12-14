# Поиск новостей AG News по заголовку

Сервис семантического поиска по каталогу из 100 000 новостных текстов.

Пользователь приходит с заголовком новости и получает пять наиболее похожих описаний статей. Поиск предназначен, например, для редактора или аналитика, которому нужно найти полный текст новости либо другие сообщения о том же событии.

## Что означает ID

Один `object_id` соответствует одной строке исходного датасета AG News и одному описанию статьи.

ID равен номеру строки в зафиксированной версии исходного датасета до удаления дублей. Поэтому ID постоянны, но не обязаны образовывать последовательность от 0 до 99 999.

## Архитектура

```mermaid
flowchart LR
    A["Заголовок"] --> B["Sentence Transformer"]
    B --> C["FP32-вектор 384"]
    C --> D["Triton Python backend"]
    D --> E["FAISS IndexFlatIP"]
    E --> F["5 ID"]
```

До запуска Triton:

1. Из датасета детерминированно выбираются 100 000 уникальных описаний.
2. Для описаний вычисляются нормализованные эмбеддинги.
3. Строится точный индекс FAISS.
4. Каталог сохраняется отдельно для расшифровки найденных ID.

Во время работы:

1. Клиент вычисляет эмбеддинг исходного текста.
2. В Triton отправляется только вектор `FP32[384]`.
3. Единственная модель Triton загружает готовый индекс при старте.
4. Сервер возвращает `INT64[5]` в порядке убывания близости.

## Данные

Источник:

- датасет: `sentence-transformers/agnews`;
- конфигурация: `pair`;
- split: `train`;
- ревизия: `e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d`;
- поля: `title`, `description`.

Правило отбора:

1. Строки читаются в исходном порядке.
2. Повторяющиеся пробельные символы заменяются одним пробелом.
3. Пустые заголовки и описания удаляются.
4. Удаляются точные дубли нормализованных описаний.
5. Берутся первые 100 000 уникальных описаний.
6. В качестве постоянного ID сохраняется номер исходной строки.

Полученный каталог:

- объектов: 100 000;
- уникальных ID: 100 000;
- уникальных описаний: 100 000;
- формат: Parquet;
- размер: 17 МБ.

Скрипт подготовки: `prepare_data.py`.

## Модель эмбеддингов

Используется предобученная модель:

- модель: `sentence-transformers/all-MiniLM-L6-v2`;
- ревизия: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`;
- устройство: CPU;
- размерность: 384;
- максимальная длина: 256 токенов;
- размер batch: 64;
- тип результата: `float32`;
- нормализация: L2-нормализация до единичной длины.

Клиент и скрипт построения индекса используют одинаковую модель, ревизию и предобработку.

Скрипт: `build_embeddings.py`.

## Мера близости и FAISS

Используется косинусная близость.

Векторы каталога и запросов приводятся к единичной длине. После этого косинусная близость равна скалярному произведению:

\[
\cos(x,y)=\frac{x \cdot y}{\|x\|\|y\|}=x \cdot y
\]

Индекс:

```text
IndexIDMap2(IndexFlatIP)
```

`IndexFlatIP` выполняет точный поиск по скалярному произведению на CPU. `IndexIDMap2` связывает позиции векторов с постоянными `object_id`.

Полный индекс содержит:

- векторов: 100 000;
- размерность: 384;
- уникальных ID: 100 000;
- размер файла: 148 МБ.

Скрипт: `build_index.py`.

## Структура проекта

```text
project/
├── Dockerfile
├── README.md
├── build_embeddings.py
├── build_index.py
├── client.py
├── compose.yaml
├── evaluate_new_queries.py
├── evaluation_queries.json
├── inspect_catalog.py
├── prepare_data.py
├── prepare_evaluation_queries.py
├── requirements.txt
├── model_repository/
│   └── faiss_search/
│       ├── config.pbtxt
│       └── 1/
│           └── model.py
└── tests/
    ├── test_error_recovery.py
    └── test_self_search.py
```

Каталог Triton содержит ровно одну модель — `faiss_search`.

## Версии окружения

Проверенный запуск:

- Ubuntu 24.04 в WSL2;
- Python 3.12.3;
- Docker 28.0.4;
- Docker Compose 2.34.0;
- Triton image: `nvcr.io/nvidia/tritonserver:25.08-py3`;
- Triton Server 2.60.0;
- FAISS CPU 1.16.1;
- PyTorch CPU 2.6.0;
- Sentence Transformers 6.3.0;
- Transformers 5.27.1.

Точные версии Python-зависимостей указаны в `requirements.txt`.

GPU не требуется.

## Подготовка окружения

Из корня репозитория:

```bash
cd project

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Токен Hugging Face необязателен. Без него загрузка также работает, но Hugging Face выводит предупреждение о лимитах запросов.

## Построение полного каталога и индекса

Подготовить каталог из 100 000 объектов:

```bash
python prepare_data.py --catalog-size 100000
```

Проверить каталог:

```bash
python inspect_catalog.py
```

Вычислить эмбеддинги:

```bash
python build_embeddings.py
```

Построить индекс:

```bash
python build_index.py
```

Созданные файлы находятся в `artifacts/`:

```text
artifacts/catalog.parquet
artifacts/catalog_metadata.json
artifacts/embeddings.npy
artifacts/index.faiss
```

Большие артефакты не хранятся в Git и воспроизводятся приведёнными выше командами.

## Контрольные суммы полного запуска

```text
catalog.parquet
0a294cd8c0cf94aea8257954b11ac85c9d2b0027971a54acabf32e5d403813b7

embeddings.npy
9946a30127cdecc0591c680cd38a659bec4149410545872b88f8a892dc8b1bf3

index.faiss
8dc09a15a8e520218c5afc138960d6705f9567220bd2d99e33894532a44f1d26
```

Контрольная сумма каталога воспроизводится при повторном запуске с той же версией PyArrow. Эмбеддинги и индекс могут иметь отличающуюся контрольную сумму на другой аппаратной платформе из-за различий вычислений с плавающей точкой.

## Время и ресурсы

Результаты полного запуска на CPU:

| Этап | Результат |
|---|---:|
| Подготовка каталога | 58,23 с |
| Вычисление 100 000 эмбеддингов | 737,47 с |
| Построение индекса FAISS | 0,054 с |
| Каталог | 17 МБ |
| Эмбеддинги | 147 МБ |
| Индекс FAISS | 148 МБ |
| Все артефакты | 311 МБ |
| RAM контейнера Triton | 268,3 MiB |
| Docker-образ с Triton | 20,3 ГБ |

## Запуск Triton

```bash
docker compose up -d --build
```

Проверить состояние:

```bash
docker compose ps
docker compose logs --tail=50
```

Ожидаемый статус модели:

```text
Model         Version   Status
faiss_search  1         READY
```

Предупреждения об отсутствии NVIDIA Driver допустимы: проект использует CPU.

Остановить сервер:

```bash
docker compose down
```

## Контракт сервиса

Вход:

```text
EMBEDDING: FP32[384]
```

Выход:

```text
NEIGHBOR_IDS: INT64[5]
```

Первым возвращается ID наиболее близкого объекта.

## Использование клиента

Поиск по произвольному тексту:

```bash
python client.py --text "Helicopter Crashes in Colombian Drug War, Kills 20"
```

Проверка известного объекта:

```bash
python client.py --object-id 0
```

Клиент:

1. Загружает ту же модель и ревизию.
2. Вычисляет нормализованный эмбеддинг.
3. Отправляет в Triton только вектор.
4. Получает пять ID.
5. Открывает соответствующие статьи из каталога.

## Проверка 1: известный объект находит себя

Запуск:

```bash
python -m unittest tests/test_self_search.py -v
```

Тест заново вычисляет эмбеддинги десяти разных исходных описаний и отправляет их в работающий Triton.

Проверенные ID:

```text
0
11216
22581
34086
45750
57516
69491
81608
93808
106223
```

Для всех десяти запросов:

- сервер вернул пять существующих ID;
- результат имел тип `INT64`;
- исходный ID находился на первом месте.

Итог:

```text
Ran 1 test
OK
```

Точные дубли нормализованных описаний удаляются при подготовке каталога. Для теста использованы объекты с однозначным первым результатом. Близкие, но не идентичные варианты текста остаются отдельными объектами.

## Проверка неправильной размерности

Запуск:

```bash
python -m unittest tests/test_error_recovery.py -v
```

Тест сначала отправляет вектор размерности 383 вместо 384. Triton возвращает ошибку. После этого отправляется корректный вектор, и сервер успешно отвечает:

```text
Invalid vector rejected; next valid request returned
[0, 27199, 28999, 60282, 63112]

OK
```

Это подтверждает, что неправильный запрос не нарушает работу следующего корректного запроса.

## Проверка 2: новые запросы и Hit@5

Запросами служат заголовки, тогда как в индекс включены только описания статей.

Ожидаемые ID записаны до запуска поиска в `evaluation_queries.json`. Они получены из исходных пар `title — description`, а не подобраны после просмотра результатов.

Запуск:

```bash
python evaluate_new_queries.py
```

Результат на полном каталоге:

| № | Запрос | Ожидаемый ID | Результат |
|---:|---|---:|---|
| 1 | Helicopter Crashes in Colombian Drug War, Kills 20 | 0 | Hit, место 1 |
| 2 | Williams nets 2 as 'Canes beat Thrashers | 111 | Hit, место 1 |
| 3 | Steve voted The X Factor winner | 222 | Hit, место 4 |
| 4 | G-8 Approves Aid for Africa, Warns Iran | 333 | Hit, место 1 |
| 5 | Bayern Munich arrives in Israel without Iranian player | 444 | Hit, место 1 |
| 6 | Looking for personal Google Maps Street View images | 555 | Hit, место 2 |
| 7 | CIA to Release More Nazi War Criminal Data | 666 | Hit, место 1 |
| 8 | Cade dal secondo piano, grave bimba | 777 | Miss |
| 9 | Iran asks France to oversee enrichment | 888 | Hit, место 1 |
| 10 | Pentagon to delay departure of brigade from Iraq | 999 | Hit, место 2 |

Итог:

```text
Queries: 10
Hits: 9
Hit@5: 9/10 = 0.900
```

## Разбор трудного примера

Запрос:

```text
Cade dal secondo piano, grave bimba
```

Ожидаемый ID:

```text
777
```

Сервис вернул:

```text
[73395, 1036, 78680, 90002, 88353]
```

Правильный объект не попал в первую пятёрку.

Запрос написан на итальянском, хотя модель `all-MiniLM-L6-v2` в основном рассчитана на английский текст. Сервис нашёл другие итальянские статьи и частично уловил слова, связанные с падением и тяжёлыми последствиями, но не восстановил точное событие.

Например, результат с ID `88353`:

```text
Title: Cede balcone urtato in processione
Description: Cadono in cinque o sei, alcuni sarebbero gravi
```

Этот результат тематически связан с падением и пострадавшими, но описывает другое событие. Возможное улучшение — использование мультиязычной модели эмбеддингов.

## Пример полного сетевого ответа

Команда:

```bash
python client.py --text \
  "Helicopter Crashes in Colombian Drug War, Kills 20"
```

Ответ сервера:

```text
Neighbor IDs: [0, 27199, 63112, 60282, 8226]
```

Расшифровка:

### 1. ID 0

```text
Title: Helicopter Crashes in Colombian Drug War, Kills 20
Description: BOGOTA, Colombia - A U.S.-made helicopter on an
anti-drugs mission crashed in the Colombian jungle on Thursday,
killing all 20 Colombian soldiers aboard, the army said.
```

Это ожидаемая статья.

### 2. ID 27199

```text
Title: Helicopter Crashes in Colombian Drug War, Kills 20
Description: BOGOTA, Colombia - A U.S.-made helicopter on ananti-drugs
mission crashed in the Colombian jungle on Thursday,killing all 20
Colombian soldiers aboard, the army said.
```

Это почти идентичная запись с отличающимися границами пробелов. Она не является точным дублем после применённой нормализации, поэтому осталась в каталоге.

### 3. ID 63112

```text
Title: 16 killed in Afghan helicopter crash
Description: A helicopter crashed in the mountains of eastern
Afghanistan, killing all 16 people on board, including at least
two American civilians, officials said Thursday.
```

### 4. ID 60282

```text
Title: U.S. coalition chopper crashes in Afghanistan
Description: A helicopter from the U.S.-led coalition force in
Afghanistan crashed on Sunday after reporting engine failure.
```

### 5. ID 8226

```text
Title: Venezuelan Military Plane Crashes, Killing 25, Union Radio Says
Description: A Venezuelan military plane crashed yesterday afternoon,
killing all 25 on board.
```

Ответ показывает, что сервис нашёл исходную статью, почти идентичную запись и несколько новостей о похожих авиационных происшествиях.

## Полная проверка

При запущенном Triton:

```bash
python -m unittest \
  tests/test_error_recovery.py \
  tests/test_self_search.py \
  -v

python evaluate_new_queries.py
```

Полученный результат:

```text
Ran 2 tests
OK

Hit@5: 9/10 = 0.900
```