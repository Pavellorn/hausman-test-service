# Hausman Test Service

Веб-сервис выполняет тест Хаусмана для заранее рассчитанных оценок моделей с фиксированными эффектами (FE) и случайными эффектами (RE). Сервис не обучает модели: клиент передаёт коэффициенты и ковариационные матрицы, а API проверяет гипотезу о состоятельности RE-оценок.

## Быстрый запуск

Требования: Python 3.12 и [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run uvicorn hausman_service.main:app --reload
```

После запуска доступны:

- Swagger UI: <http://localhost:8000/docs>
- OpenAPI: <http://localhost:8000/openapi.json>
- Health check: <http://localhost:8000/health>

Запуск в Docker:

```bash
docker compose up --build
```

## HTTP API

`POST /api/v1/hausman-tests`

Порядок строк и столбцов ковариационной матрицы задаётся через `parameter_order`. Это позволяет сопоставлять коэффициенты по именам и не зависеть от порядка ключей JSON. Наборы параметров FE и RE должны совпадать.

Пример запроса:

```bash
curl -X POST http://localhost:8000/api/v1/hausman-tests \
  -H 'Content-Type: application/json' \
  -d '{
    "fe": {
      "coefficients": {"const": 1.2, "experience": 0.7},
      "covariance": {
        "parameter_order": ["const", "experience"],
        "values": [[0.09, 0.0], [0.0, 0.16]]
      }
    },
    "re": {
      "coefficients": {"const": 1.0, "experience": 0.2},
      "covariance": {
        "parameter_order": ["const", "experience"],
        "values": [[0.04, 0.0], [0.0, 0.07]]
      }
    },
    "alpha": 0.05,
    "singular_strategy": "strict"
  }'
```

Пример ответа:

```json
{
  "test": "hausman",
  "null_hypothesis": "RE estimates are consistent.",
  "alternative_hypothesis": "RE estimates are inconsistent; FE estimates are consistent.",
  "statistic": 3.577777777777777,
  "p_value": 0.16714578406668562,
  "critical_value": 5.991464547107979,
  "degrees_of_freedom": 2,
  "alpha": 0.05,
  "decision": "fail_to_reject_null",
  "interpretation": "The null hypothesis is not rejected: the data provide no evidence against consistency of RE estimates at the selected significance level.",
  "coefficient_difference": {
    "const": 0.19999999999999996,
    "experience": 0.49999999999999994
  },
  "diagnostics": {
    "requested_strategy": "strict",
    "used_strategy": "strict",
    "covariance_difference_rank": 2,
    "covariance_difference_size": 2,
    "condition_number": 1.8,
    "minimum_eigenvalue": 0.049999999999999996,
    "warnings": []
  }
}
```

### Стратегии для вырожденной матрицы

Поле `singular_strategy` принимает два значения:

- `strict` — режим по умолчанию. Разность ковариационных матриц должна иметь полный ранг и быть численно устойчивой. Иначе API возвращает `400` с кодом `singular_covariance_difference`.
- `pseudoinverse` — используется псевдообратная матрица Мура-Пенроуза. Число степеней свободы уменьшается до эффективного ранга матрицы, а ответ содержит предупреждение в `diagnostics.warnings`.

Автоматического переключения со строгого режима на псевдообратный нет: такое переключение меняет статистическую интерпретацию результата и поэтому должно быть явным решением клиента.

## Статистическая логика

Для вектора разностей коэффициентов

```text
d = beta_FE - beta_RE
```

и разности ковариационных матриц

```text
S = Cov(beta_FE) - Cov(beta_RE)
```

рассчитывается статистика

```text
H = d.T * inverse(S) * d
```

При нулевой гипотезе статистика имеет асимптотическое распределение хи-квадрат. В строгом режиме число степеней свободы равно числу сравниваемых коэффициентов. В режиме псевдообратной матрицы используется эффективный ранг `S`.

Решение принимается по p-value:

- `p_value < alpha` — `reject_null`: RE-оценки считаются несостоятельными, предпочтительна FE-модель;
- `p_value >= alpha` — `fail_to_reject_null`: оснований отвергнуть состоятельность RE-оценок нет.

До расчёта сервис проверяет:

- наличие и уникальность имён параметров;
- совпадение наборов параметров внутри модели и между FE/RE;
- размер ковариации относительно числа коэффициентов;
- конечность всех чисел;
- симметричность ковариационных матриц;
- положительную полуопределённость ковариаций FE и RE;
- положительную полуопределённость разности `Cov(FE) - Cov(RE)`;
- ранг и число обусловленности разности ковариаций.

## Ошибки

API использует единый формат:

```json
{
  "error": {
    "code": "parameter_set_mismatch",
    "message": "Coefficient keys and covariance parameter_order must match within a model.",
    "details": {
      "missing": ["experience"],
      "unexpected": ["age"]
    }
  }
}
```

Коды HTTP разделены по смыслу:

- `422` — JSON не соответствует Pydantic-схеме: неверный тип, неизвестное поле, пустой обязательный объект, `alpha` вне диапазона `(0, 1)`;
- `400` — структура запроса корректна, но нарушен доменный инвариант или предпосылка теста;
- `500` — непредвиденная ошибка сервера или сбой численного алгоритма.

## Архитектура

```text
src/hausman_service/
├── domain/          # сущности, value objects, ошибки и порт калькулятора
├── application/     # Pydantic-схемы, порт и interactor сценария
├── infrastructure/  # NumPy/SciPy-адаптер, стратегии решения и Dishka
├── presentation/    # FastAPI-роутер и HTTP-обработчики ошибок
└── main.py          # composition root
```

Зависимости направлены внутрь:

- домен использует только стандартную библиотеку;
- application зависит от домена, Pydantic и стандартной библиотеки;
- инфраструктура реализует доменный порт и скрывает NumPy/SciPy;
- presentation знает только контракт сценария и HTTP;
- выбор реализаций находится в composition root и конфигурации Dishka.

Основные элементы модели:

- `CoefficientVector` и `CovarianceMatrix` — неизменяемые value objects с собственными инвариантами;
- `ModelEstimate` — согласованная оценка модели;
- `HausmanSpecification` — агрегат, выравнивающий FE и RE по именам параметров;
- `HausmanCalculator` — доменный порт численного расчёта;
- `StrictMatrixSolver` и `PseudoinverseMatrixSolver` — взаимозаменяемые стратегии;
- `HausmanTestInteractor` — сценарий, не связанный с FastAPI или конкретным вычислительным адаптером.

Хранилище, брокер сообщений и фоновые задачи не добавлены: запрос является коротким чистым вычислением без состояния. Их использование увеличило бы инфраструктурную сложность, но не решило бы задачу предметной области.

## Проверки качества

```bash
make check
```

Команда запускает:

- `ruff check` и `ruff format --check` — стиль, форматирование и статический анализ;
- `mypy` в строгом режиме;
- `pytest` с branch coverage и порогом 90%.

Тесты разделены на три уровня:

- unit — инварианты домена, численный адаптер и обе стратегии;
- integration — interactor с реальным SciPy-адаптером и выравниванием параметров;
- API — успешный контракт, `400`, `422`, OpenAPI и диагностический ответ.

CI выполняет те же проверки в GitHub Actions.

## Принятые ограничения

- Сервис принимает только готовые оценки; обучение FE/RE не входит в сценарий.
- Сравниваются одинаковые наборы коэффициентов. Неявное пересечение наборов не выполняется, потому что оно может скрыть ошибку клиента.
- Отрицательно определённая или существенно неопределённая разность ковариаций не преобразуется автоматически: классический тест в таком случае неприменим.
- Допустимые численные погрешности учитываются относительным порогом `1e-12`; заметные нарушения не маскируются округлением.
