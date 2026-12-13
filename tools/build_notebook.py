"""Make the standalone notebook from the same functions used in run.py."""
import ast
import json
from pathlib import Path
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, src, hidden=False):
    cell = {"cell_type": kind, "id": f"price-{len(cells):02d}", "metadata": {},
            "source": dedent(src).strip().splitlines(keepends=True)}
    if kind == "code":
        compile("".join(cell["source"]), "<notebook>", "exec")
        cell.update(outputs=[], execution_count=None)
        if hidden:
            cell["metadata"] = {"jupyter": {"source_hidden": True}, "collapsed": True}
    cells.append(cell)


def md(s):
    add("markdown", s)


def code(s):
    add("code", s)


def module(name, title, train=False):
    # All project definitions live in the notebook namespace. Keep external imports.
    src = (ROOT / "price_model" / f"{name}.py").read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ImportFrom) and n.level:
            for i in range(n.lineno - 1, n.end_lineno):
                lines[i] = ""
    src = "".join(lines)
    if train:
        src = 'if MODE == "train":\n' + indent(src, "    ")
    add("code", "#@title " + title + "\n" + src, hidden=True)


md("""
# Максимальная цена покупателя
**RuBERT + CatBoost + offer-ranker-v1 · Services v2**

По умолчанию запускается новое обучение на CUDA. Контрольный Macro-F1 **0,8909** относится к прежней версии.
Результаты текущего запуска появятся в разделе 7.

В трёх категориях берём среднее двух оценок. В Services учитываем также голос
ранжировщика. Он может изменить и победителя, и решение о выдаче цены.

На входе переписка, на выходе дословная цена из сообщения покупателя или `NONE`.
Ищем максимальную сумму, которую человек готов заплатить. Для диапазона берём верхнюю границу.
Обозначения тысяч, валюту и пробелы нужно сохранить. Если человек готов заплатить «12,5к»,
ответ «12500» не даст балл. Поэтому модель выбирает фрагмент исходного текста.

## 1. Как запустить

* **В Google Colab** выберите GPU, выполните все ячейки и загрузите `avito_price_ranker.zip` в окне выбора файлов.
  В конце скачайте `diagnostics.zip`. Внутри есть готовый `answer.csv` и данные для анализа.
* **Локально** откройте ноутбук из распакованной папки проекта в окружении с зависимостями из README.
* **replay** заново извлекает кандидатов, собирает прогнозы основных моделей и голоса ранжировщика
  и подбирает пороги на train. Этот режим всегда использует прежний список кандидатов и работает на CPU без весов.
* **train** обучает обе части решения, включая offer-ranker-v1.
  Достаточно трёх исходных CSV. Нужны веса ai-forever/ruBert-base и cointegrated/rubert-tiny2 с Hugging Face или из кеша.

Код решения встроен в ноутбук. У обучения три профиля.

| PROFILE | Что проверяем |
|---|---|
| **services_v2** | Новый контекст, нормализация ₽, дополнительные кандидаты и три задачи для Services |
| context | Только нормализация ₽ и новый контекст, прежние кандидаты и две головы |
| classic | Повторное обучение прежней архитектуры |

Для сравнения с сохранённым запуском выберите `MODE = "replay"`. Профиль при этом игнорируется.
После смены параметров перезапустите выполнение с первой ячейки.

| Контрольный запуск на val | Goods | Transport | Realty | Services | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| RuBERT | 0,9287 | 0,9329 | 0,8946 | 0,6304 | 0,8466 |
| CatBoost | 0,9126 | 0,9260 | 0,8509 | 0,7273 | 0,8542 |
| Смесь 50/50 | 0,9397 | 0,9454 | 0,8959 | 0,6512 | 0,8580 |
| **Итог с голосом** | **0,9397** | **0,9454** | **0,8959** | **0,7826** | **0,8909** |
""")
code("""
#@title Режим и устройства
MODE = "train"  #@param ["train", "replay"]
PROFILE = "services_v2"  #@param ["services_v2", "context", "classic"]
DEVICE = "cuda"  #@param ["cuda", "auto", "cpu"]
CATBOOST_DEVICE = "cpu"  #@param ["cpu", "cuda"]
PRECISION = "auto"  #@param ["auto", "fp16", "bf16", "fp32"]
FOLDS = 3  #@param {type:"integer"}
EPOCHS = 3  #@param {type:"integer"}
BATCH_SIZE = 8  #@param {type:"integer"}
ACCUMULATION = 4  #@param {type:"integer"}
""")
base = (ROOT / 'requirements-replay.txt').read_text().splitlines()
extra = [s for s in (ROOT / 'requirements.txt').read_text().splitlines()
         if not s.startswith(('-r', 'torch')) and s.strip()]
code(f"""
import sys
import subprocess
from pathlib import Path

from importlib.util import find_spec
IN_COLAB = find_spec("google") is not None and find_spec("google.colab") is not None
if IN_COLAB:
    packages = {base!r}
    if MODE == "train":
        packages += {extra!r}
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
if MODE == "train":
    import torch
    if "cuda" in (DEVICE, CATBOOST_DEVICE) and not torch.cuda.is_available():
        raise RuntimeError("Включите GPU в Colab или выберите cpu для обеих моделей.")
    print("CUDA", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "недоступна")
print("Режим", MODE, "· Профиль", PROFILE if MODE == "train" else "classic")
""")
md("""
## 2. Данные и очистка

У каждого диалога есть строковый `chat_id`, категория `vertical` и массив сообщений `payload`.
В train и val присутствует `target`. Покупатель обозначен `side=false`.

Из train удаляем дубликаты и неразрешимые конфликты. Исключаем совпадения с текстами val.
Встроенный список ручных правок касается только train. Спорные дополнительные исправления из
других экспериментов не применяются. Валидация служит для отчёта, финальный ответ строится для test.
""")
code("""
from io import BytesIO
from tempfile import mkdtemp
from zipfile import ZipFile

def locate_inputs():
    required = ["data/train.csv", "data/val.csv", "data/test.csv"]
    if MODE == "replay":
        required += ["reference/answer.csv", "reference/metrics.json", "reference/scores.zip"]
    roots = [Path.cwd(), Path.cwd() / "avito_price_ranker"]
    for folder in roots:
        if all((folder / f).is_file() for f in required + ["label_fixes.csv"]):
            return folder
    if Path("avito_price_ranker.zip").is_file():
        uploaded = {"avito_price_ranker.zip": Path("avito_price_ranker.zip").read_bytes()}
    elif IN_COLAB:
        from google.colab import files
        print("Загрузите avito_price_ranker.zip." if MODE == "replay" else
              "Загрузите avito_price_ranker.zip или одновременно train.csv, val.csv и test.csv.")
        uploaded = files.upload()
    else:
        uploaded = {p.name: p.read_bytes() for name in ("train.csv", "val.csv", "test.csv")
                    for p in (Path.cwd() / name, Path.cwd() / "data" / name) if p.is_file()}
    folder = Path(mkdtemp(prefix="avito-ranker-"))
    archives = [k for k in uploaded if k.lower().endswith(".zip")]
    if archives:
        with ZipFile(BytesIO(uploaded[archives[0]])) as z:
            for filename in required:
                hits = [n for n in z.namelist() if n == filename or n.endswith("/" + filename)]
                if len(hits) != 1:
                    raise ValueError(f"В архиве нужен один файл {filename}")
                path = folder / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(hits[0]))
    else:
        if MODE == "replay":
            raise FileNotFoundError("Для replay нужен полный архив avito_price_ranker.zip")
        (folder / "data").mkdir()
        for filename in required:
            key = Path(filename).name
            if key not in uploaded:
                raise FileNotFoundError(key)
            (folder / filename).write_bytes(uploaded[key])
    (folder / "label_fixes.csv").write_text(FIXES, encoding="utf-8")
    if MODE == "train":
        (folder / "reference").mkdir(exist_ok=True)
        (folder / "reference/metrics.json").write_text(CONTROL, encoding="utf-8")
    return folder

PROJECT = locate_inputs()
print("Данные", PROJECT)
""".replace("from io import BytesIO", "from io import BytesIO\nFIXES = " +
            repr((ROOT / "label_fixes.csv").read_text(encoding="utf-8")) + "\nCONTROL = " +
            repr((ROOT / "reference/metrics.json").read_text(encoding="utf-8"))))
md("""
## 3. Извлечение вариантов цены

Разбиваем реплику на слова, числа и знаки с координатами символов. Сохраняем несколько границ
вокруг одной суммы. Например, «12,5» и «12,5к» конкурируют как две разные строки.
Часть идентификаторов и физических величин исключается сразу. Неоднозначные числа
остаются для оценки моделями. Цена продавца и его реакция помогают понять контекст,
но вернуть можно только дословный фрагмент из сообщения покупателя.
""")
module("text", "Токенизация, словари и поиск фрагментов")
module("mentions", "Services · ставки, подсказки и группировка написаний")
module("candidates", "Признаки суммы и сравнение с другими числами в чате")
module("features", "Контекст сообщения и реакции собеседника")
module("data", "Очистка train и групповые разбиения")
code("""
#@title Какие варианты получает модель
import pandas as pd
from IPython.display import display

enhanced = MODE == "train" and PROFILE == "services_v2"
examples = ["За 3500₽ заберу", "Бюджет 10–12 тысяч", "1500 за 1 кв. м", "3 метра, готов за 800"]
display(pd.DataFrame([
    {"Сообщение": t, "Кандидат": t[a:b], "Начало группы": anchor if enhanced else None,
     "Подсказка": hint, "Правило": rule}
    for t in examples for a, b, hint, anchor, rule, _ in buyer_mentions(t, enhanced)
]))
""")
md("""
## 4. Архитектура ансамбля

**RuBERT** кодирует сообщение с ценой и соседние реплики. Для каждого фрагмента берём
представления CLS, первого и последнего токена и среднее по фрагменту. После проекции получаем
192 текстовых признака. Ещё 96 даёт проекция числовых признаков и категории. Головы
получают общий вектор размерности 288.

### Новый вход RuBERT

В профилях `context` и `services_v2` быстрый токенизатор раскрывает ₽ в слово «руб» с привязкой
к исходному символу. Ответ копируется из оригинального текста. В Services короткие реплики
оставляют больше места для соседей и начала разговора. Полный вход ограничен 256 токенами.

### Три задачи в Services v2

1. Оценить, является ли упоминание денежной суммой. Подсказки для обучения берём из валют,
   ставок, дат, размеров и точных ответов train. Чужая цена может быть деньгами даже при метке NONE.
2. Оценить готовность автора платить. Для каждого упоминания перемножаем вероятности денег и
   предложения. Самое сильное упоминание определяет наличие предложения во всём чате.
3. Выбрать точное написание. Сначала сравниваем упоминания, затем распределяем вес каждого
   между его вариантами. У «3500» и «3500₽» из одного места общий вес. Два разных сообщения
   с одной суммой сохраняют разные контексты.

В train используем сложение двух основных потерь и дополнительной потери распознавания денег с весом 0,2.
Её метки частичные. Любой кандидат по-прежнему может выиграть. Дополнительная ручная разметка не нужна.

### Две основные задачи в остальных категориях и прежних профилях

1. Первая голова определяет, есть ли предложение в чате. Берём максимум логитов и применяем сигмоиду.
2. Вторая распределяет вероятность между фрагментами диалога через softmax. Вероятности
   одинаковых написаний суммируются. При обучении неправильные границы той же суммы получают
   двойной вес в знаменателе. В чатах без цены обучается только первая голова.

Итог RuBERT равен произведению вероятности наличия предложения и условной вероятности строки.

**CatBoost** решает задачу точного совпадения строки с эталоном. Ему доступны численные и
категориальные признаки, ближайшие слова и бинарный словарь до 600 слов. Словарь и нормализация
числовых признаков строятся на обучающей части каждого фолда.

### Ранжировщик offer-ranker-v1

Ранжировщик обучается на всех категориях. В итоговой смеси он участвует только для Services.
Его оценка кандидата — среднее трёх чисел.

* Небольшая нейросеть сравнивает варианты цены внутри чата с учётом варианта NONE.
  Текст окна кодирует замороженный RuBERT-tiny2. Обучаются слои над его представлениями.
* CatBoost Exact предсказывает совпадение с эталонной строкой.
* CatBoost Offer обучается на точных ответах, пересекающихся вариантах написания и
  отрицательных диалогах. Другие суммы в положительных чатах исключены из этой ветки.

По отложенным прогнозам train выбираем порог ранжировщика. Если победитель достигает порога,
его строка получает голос 1. Если ранжировщик воздержался, у всех вариантов голос 0.

### Как считается итоговый балл

```text
Goods, Realty, Transport    0,50 × RuBERT + 0,50 × CatBoost
Services                    0,40 × RuBERT + 0,40 × CatBoost + 0,20 × голос
```

Сравниваем написания посимвольно. Например, голос за «тысяч 5» не переходит к «5».
При нулевом голосе веса для Services остаются 0,40 и 0,40.
Для итогового балла заново выбираем отдельный порог каждой категории.


Модели используют три групповых разбиения train. Для чата train сохраняем прогноз фолда,
на котором этот чат не участвовал в обучении (OOF). Для val и test усредняем оценки трёх фолдов.
""")
module("inputs", "Нормализация ₽ и динамический контекст", train=True)
module("hierarchy", "Баллы упоминаний и варианты записи цены", train=True)
module("rubert", "Окна RuBERT, головы и функции потерь", train=True)
module("training", "Обучение CatBoost и RuBERT по фолдам", train=True)
module("scoring", "Выбор строки и расчёт точного F1")
module("ranker", "offer-ranker-v1 · RuBERT-tiny2, нейросеть и два CatBoost", train=True)
module("votes", "Порог ранжировщика и голос за точную строку в Services")
module("pipeline", "Подготовка, восстановление прогнозов и проверка ответа")
md("""
## 5. Проверка покрытия

Измеряем, в скольких положительных чатах эталонная строка вообще есть среди кандидатов.
Если генератор не нашёл эталон, такой чат не превращается в отрицательный пример при обучении.
При подсчёте F1 он всё равно учитывается.
""")
code("""
cfg = Settings(root=PROJECT, mode=MODE, profile=PROFILE, device=DEVICE, catboost_device=CATBOOST_DEVICE,
               precision=PRECISION, folds=FOLDS, epochs=EPOCHS, batch_size=BATCH_SIZE,
               accumulation_steps=ACCUMULATION)
data = prepare(cfg)
coverage = pd.DataFrame([
    {"Выборка": split, "Категория": v, "Цен в эталоне": values[v]["T"],
     "Найдено строк": values[v]["covered"], "Покрытие": values[v]["recall"]}
    for split, values in data.coverage.items() for v in VERTICALS
])
display(coverage.round(4))
if cfg.profile == "services_v2":
    service_rows = data.candidates.loc[data.candidates.vertical.eq("Services")]
    print("Варианты в Services", len(service_rows), "· Упоминания",
          len(service_rows.drop_duplicates(["chat_id", "message_id", "anchor"])))
    print("Дополнительные варианты", service_rows.variant_rule.ne("").sum())
""")
md("""
## 6. Получение оценок

**В режиме train следующая ячейка запускает обучение.** С настройками по умолчанию это
три фолда, по три эпохи основного RuBERT и девять эпох небольшой сети ранжировщика.
Для CatBoost используются фиксированные параметры. Если не хватает видеопамяти,
уменьшите BATCH_SIZE до 4 и увеличьте ACCUMULATION до 8.

В режиме replay сверяются границы кандидатов, их значения и фильтр идентификаторов.
Для train и val восстанавливаем голос из оценок трёх веток победителя ранжировщика.
Для test используем его сохранённую цену или NONE. Финальные оценки и пороги пересчитываются.
Контрольный answer.csv нужен только для сверки после расчёта.
""")
code("""
scored, runtime = get_scores(cfg, data)
display(scored[["vertical", "price", "bert", "catboost", "ranker_vote", "blend", "likely_identifier"]].head(8).round(4))
""")
md("""
## 7. Пороги и метрики

У каждого чата побеждает кандидат с максимальной оценкой. При равенстве выше ставится
большая сумма, затем более длинная строка. Если победитель не проходит порог или кандидатов нет,
возвращаем `NONE`. Итоговый порог каждой категории выбирается по максимальному точному F1 на OOF train.

Для каждой категории **F1 = 2C / (P + T)**, где P — число выданных цен, T — число эталонных цен,
C — число дословных совпадений цен. Пары NONE / NONE в числитель не попадают.
Итоговый результат — среднее четырёх F1.
""")
code("""
report, validation, answer = finish(cfg, data, scored, runtime)
labels = {"bert": "RuBERT", "catboost": "CatBoost", "shared": "Смесь 50/50", "blend": "Итог с голосом"}
scores_table = []
for branch, result in report["models"].items():
    metrics = result["frozen_thresholds"]
    scores_table.append({"Модель": labels[branch], **{v: metrics[v]["f1"] for v in VERTICALS},
                         "Macro-F1": metrics["macro_f1"]})
display(pd.DataFrame(scores_table).set_index("Модель").round(4))
ensemble = report["models"]["blend"]
if "val_change" in report:
    change = report["val_change"]
    print("Изменение относительно контрольной валидации")
    display(pd.DataFrame([change]).round(5))
display(pd.DataFrame([
    {"Services": split, "F1": ensemble[key]["Services"]["f1"], **ensemble["diagnostics"][split]["Services"]}
    for split, key in [("train_oof", "train_oof_calibration"), ("val", "frozen_thresholds")]
]).set_index("Services").round(4))
display(pd.DataFrame([
    {"Категория": v, "Порог": ensemble["thresholds"][v], **ensemble["frozen_thresholds"][v],
     **{k: ensemble["diagnostics"]["val"][v][k] for k in ("extra", "miss", "wrong_price")}}
    for v in VERTICALS
]).set_index("Категория").round(4))
""")
md("""
## 8. Разбор Services

Пример из контрольного запуска. В чате ниже покупатель пишет «Хотелось бы в тысяч 5 уложиться конечно максимум».
Обе строки, «5» и «тысяч 5», присутствуют в его сообщении. В смеси 50/50 короткая строка
набирает 0,5457, полная — 0,3328. Ранжировщик голосует за полную запись.
Теперь «тысяч 5» набирает 0,4662, а «5» — 0,4366. Это меняет победителя.

В контрольной валидации Services из 47 эталонных цен генератор нашёл 45. После голосования
42 оказались первыми, 36 прошли порог. Ошибки сохраняются в диалогах о выкупе товаров,
сравнении чужих цен и неоднозначных тарифах. Оценка на скрытом тесте неизвестна.
""")
code("""
#@title Пример. Можно подставить другой chat_id из val
CHAT_ID = "44149943598"  #@param {type:"string"}
case = validation.loc[validation.chat_id.eq(CHAT_ID)]
if len(case):
    print("Эталон", case.iloc[0].target, "· Ответ", case.iloc[0].target_price)
    columns = ["price", "message_id", "anchor", "bert_money", "bert_offer", "bert", "catboost", "shared", "ranker_vote", "blend"]
    display(scored.loc[scored.chat_id.eq(CHAT_ID), [k for k in columns if k in scored]]
            .sort_values("blend", ascending=False).round(4))
else:
    print("Такого чата нет в val.")
""")
md("""
## 9. Выгрузка

Файл `answer.csv` содержит только `chat_id,target_price`. Проверяем совпадение ID с test и
точное присутствие каждой цены в сообщениях покупателя. В `diagnostics.zip` записаны
готовый ответ, прогнозы по кандидатам, метрики и ошибки на val. Веса моделей в него не входят.
""")
code("""
#@title Скачать в Colab
DOWNLOAD_ANSWER = False  #@param {type:"boolean"}
DOWNLOAD_DIAGNOSTICS = True  #@param {type:"boolean"}
validate_answer(data.test, answer)
print("Строк в answer.csv", len(answer))
print("Папка запуска", cfg.output_dir)
display(answer.head())
if IN_COLAB:
    from google.colab import files
    if DOWNLOAD_ANSWER:
        files.download(str(cfg.output_dir / "answer.csv"))
    if DOWNLOAD_DIAGNOSTICS:
        files.download(str(cfg.output_dir / "diagnostics.zip"))
""")

notebook = {
    "cells": cells, "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
                 "language_info": {"name": "python"}, "colab": {"name": "solution.ipynb", "provenance": []}},
}
(ROOT / "solution.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
