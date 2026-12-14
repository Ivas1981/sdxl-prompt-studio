# TODO — исправления по audit1.md

- **Дата:** 2026-12-14
- **Источник:** `audit1.md` (статический аудит + проверка замечаний по текущему коду)
- **Статус:** P0–P3 реализованы (кроме отложенной пользователем полной session-изоляции); 448 тестов зелёные, ruff clean

## Решения пользователя

| Вопрос | Решение |
|---|---|
| Объём | Всё сразу: P0–P3 |
| Тумблер «Exposure area» в конвертере | Реализовать проверку повтора зоны через ledger |
| Глобальные `_JOB`/`_PENDING`/`_CHAT_JOB` | Минимально: очищать `_PENDING` при смене файла, задокументировать single-user; полная session-изоляция — позже |
| Противоречия промптов | Исправить в этом раунде |
| Производительность и новые функции | Включить в план (P3) |

---

## 0. Вердикт по audit1.md

### 0.1. Критические (раздел 1) — все 8 подтверждены

| ID | Замечание | Подтверждение в коде |
|---|---|---|
| 1.1 | Переобработка редактора падает и зависает | `ui_editor.py:516` кладёт строку профиля; `:593` передаёт её в `finalize_scene` (ожидает dict); вызов вне `try`; `_JOB["running"]` не сбрасывается |
| 1.2 | Регенерация чата теряет ответ и зацикливает ретраи | `ui_chat.py:221` `pop()`, `:234` rollback = `len(msgs)` после pop, `:531` `del msgs[target:]` ничего не удаляет, `:372-388` снова запускает генерацию |
| 1.3 | Тумблер Exposure area в конвертере мёртвый | В `ViolationType` нет `exposure_repeat`; `pipeline._filter_reask_violations` фильтрует несуществующее значение; конвертер не формирует это нарушение |
| 1.4 | Конфликт ремонтов negative | `remove_negative_contradictions` проверяет `w in pos_low` (подстрока): `text` удаляется при `texture`, `clothed` — при `unclothed`, `fabric` — при `fabric`; `ensure_negative_specificity` добавляет `clothed, fabric`, фильтр их снимает |
| 1.5 | `slots_from_name` теряет place у 2-словных имён | `len(parts) > 2`; для `0007_maid_kitchen` place/action пустые → `is_complete()` False → дедуп не видит сцену |
| 1.6 | Пустой ответ LLM → синтетическая сцена | `repair_positive_layers("")` не имеет early-return: `_insert_gaze("")` возвращает gaze, далее spatial/shot/style/padding |
| 1.7 | «Сбросить зависший прогон» не останавливает воркер | `reset()` подменяет `_state`/`_future` и очищает `_stop_event`, не останавливая старый future в `ThreadPoolExecutor(max_workers=1)` |
| 1.8 | Глобальные `_JOB`/`_PENDING` не привязаны к файлу | Смена `editor_source` сбрасывает undo/selection, но не `_PENDING`; диффы хранят индексы старого файла |

### 0.2. Серьёзные (раздел 2) — 17 подтверждены, 2.3 частично

- **2.1** CLI Ctrl+C: в `main.py` нет `KeyboardInterrupt`/`request_stop` — подтверждено.
- **2.2** Нет busy-гейта между конвертером/генератором/редактором/чатом; `ensure_model_loaded`/`unload_all_models` могут выгрузить чужую модель — подтверждено.
- **2.3** Hot-reload `PROFILES`: **частично**. `_render_hot_reload` перезагружает модули, но не вызывает `st.rerun()`; `app.py` импортирует `PROFILES` при старте. В текущем рендере список старый, на следующем rerun переимпортируется свежий. Фикс: `st.rerun()` после reload или `profiles_module.PROFILES`.
- **2.4** UI-кодировки строже CLI: `json.load(uploaded)` без BOM, TXT строго `utf-8`; `loaders` умеет `utf-8-sig`/`cp1251` — подтверждено.
- **2.5** `check_world_coherence` комментарий про strong vocabulary не реализован; `infer_world` при равенстве выбирает по порядку словаря — подтверждено.
- **2.6** `rewrite_world_conflict` только fantasy/cyberpunk; docstring про «after retries», а вызов на первом ответе `process_scene` — подтверждено.
- **2.7** `_trim_description` режет с хвоста; environment/light могут быть срезаны первыми — подтверждено.
- **2.8** `failed_checks`: accepted-путь пишет `all_types()` (включая soft; до `_filter_reask`), best-путь — только blocking в виде dict — подтверждено.
- **2.9** Финальный best-verify не передаёт `used_outfits`, `camera_terms_to_avoid`, `name_evidence`, `role`, `world` — подтверждено (`generator_runner.py:1115-1127`).
- **2.10** Appearance-слова (`old`, `short`, `tall`, `thin`, `fat`) вычищаются из всех сегментов до secondary-маркера, whitelist нет — подтверждено.
- **2.11** `response_parser._SINGLE_LINE` включает `NEGATIVE`; маркеры в одной строке не распознаются — подтверждено.
- **2.12** `force_placeholder_start` обрабатывает только `{prompt}` и ведущий `{...}`; `{subject}`, `{scene}`, `{concept}` в середине остаются — подтверждено.
- **2.13** Противоречия промптов подтверждены:
  - `base_system.txt`: правило 2 `optional gaze/spatial/shot` vs правило 3 «must contain once»;
  - `generator.txt`: правило 8 «Do not repeat the skeleton wording» vs правило 2 с точными строками;
  - скелетон заканчивается `photorealistic`; у `anime_booru` `camera_terms_to_avoid` включает `photorealistic`;
  - «seven labelled lines» в файлах vs «six labels» в `generator_runner.py:839,1302` vs «three labels» в `pipeline.py:917`;
  - NSFW `compact_overlay` содержит «Random exposure is allowed»;
  - fallback `DEFAULT_BASE_SYSTEM` в `profiles.py:33` всё ещё «output must be valid JSON».
- **2.14** `prompt_tweaks.DEFAULTS` (`end`, `False`) ≠ `config/prompt_tweaks.json` (`start`, `true`) — подтверждено.
- **2.15** `_theme_requires_override` понимает только английские маркеры — подтверждено.
- **2.16** Дубликат ключа `"man"` в `BANNED_INFLECTIONS` (`rules.py:582,590`) — подтверждено.
- **2.17** `eval_prompt.py`: `load_config` без fallback (падает без `config.json`), `cfg` читается дважды; `eval_compare.py:53` печатает `temp 0.8` вместо фактического дефолта. Нормализацию `_`/`-` в метриках проверить отдельно.
- **2.18** `tests/conftest.py` изолирует loguru, но `AppTest` импортирует `app.py`, который снова добавляет sink в реальный `logs/app.log`; `test_ui_smoke.py:19` зависит от `ui_redesign=True` — подтверждено.

### 0.3. Мелкие (раздел 3) — в основном подтверждены

Подтверждено: `//v1` при `base_url` с `/`; ранний «Стоп» не финализирует `stats` (consumer `break` до post-loop кода генератора; `_CHAT_JOB["stopped"]` ставится в `finally`, но `stats` остаётся с нулями); `_parse_params_b` → 7.0; `max_scene_number`/name pattern — 3–4 цифры; `config.example.json` без `reask_*` и с `127.0.0.1` против `localhost`; `sanitize_negative` режет хвост (`kept[:max_tags]`); `export_subset` неатомарен, TXT без имён; сохранение меняет mtime → `editor_source` считается новым файлом → сброс undo/selection; `check_file` хэширует весь файл; `append_scene_to_output` перезаписывает весь файл; `asyncio.run` на сцену; `infer_world` трижды; дублирующий `if "chat_stats"`; `run.bat` без venv; `ui_components.BUILD="2026-11-16"` и `THEME_CSS` без fallback; CI только Python 3.11 и узкий ruff; сообщение валидатора `NNN_theme_location_action`; `normalize_name` docstring `NNN_theme`, дубль `into`; `PLACEHOLDERS` с `"{ scientist}"`.

Уточнения:
- `qwen-small` содержит широкие `qwen2/qwen3`, а исключение `"vl"` — подстрока в `qwen-instruct`; оба замечания верны, но это разные пресеты.
- `.gitignore` игнорирует `docs/` — это осознанное требование (docs не публикуем); стоит задокументировать, а не считать багом.

### 0.4. README ↔ код (раздел 4)

Все расхождения подтверждены: 12 строк таблицы против 13 пресетов (нет Mistral NeMo), Qwen Instruct `3.8`; «слои 4, 6, 8» при spatial = 7, shot/style = 8; hard rule 5 «первый слой» против сканирования `outfit_from_positive` до 5 сегментов; «до 10 тегов» против `negative_min_tags=8`; «8 базовых» против fallback `DEFAULT_BASE_NEGATIVE` (11); дерево `Converter/` и неполный состав; `_sampling_for` комментарий `0.2 for gemma-dense` против `0.6`; «Environment/light нельзя сокращать первыми»; логи без positive/negative против фрагментов наряда в WARNING; WORLD только fantasy/cyberpunk; fallback «очищенный вход» против синтетической сцены. Уточнение: «1 — один повтор (по умолчанию)» находится в `app.py:883`, а не в README; по сути замечание верно (`rules.json` = 2).

### 0.5. Безопасность (раздел 5)

Подтверждено: plaintext-ключ/HTTP документированы; `save_config` не выставляет права 600; логи содержат фрагменты нарядов; `eval_prompt.py` по умолчанию `--profile nsfw` и откровенный `--comment`; `.gitignore` закрывает `outputs/logs/config`.

---

## 1. Этап 0 — подготовка

- [x] Ветка `fix/audit1`.
- [x] Базовая линия: `py -3.14 -m pytest tests/ -q` (~360 тестов зелёные), `ruff check .`.
- [x] Добавить регрессионные тесты на каждый P0 до фиксов (TDD).

---

## 2. Этап 1 — P0: критические баги (1.1–1.8)

- [x] **1.1. Редактор: `_reprocess_worker`**
  - файлы: `ui_editor.py`
  - `get_profile(job["profile"])` для `finalize_scene` (dict), строку оставить для `build_system_prompt`;
  - весь цикл воркера в `try/except/finally`, сброс `_JOB["running"]=False`, запись `_JOB["error"]`;
  - тест: worker с fake-клиентом → нет `AttributeError`, `running=False`, дифф создаётся.

- [x] **1.2. Чат: регенерация**
  - файлы: `ui_chat.py`
  - сохранять popped assistant и rollback target до pop;
  - при ошибке восстанавливать ответ и историю; подавлять авто-рестарт `_render_pending` после неудачной регенерации;
  - проверять модель до pop;
  - тест: ошибка регенерации → история не меняется, автозапуска нет.

- [x] **1.3. Конвертер: Exposure area**
  - файлы: `converter/pipeline.py`, `converter/schema.py`, `converter/rules.py`
  - добавить `ViolationType.EXPOSURE_REPEAT` (или строковый флаг как в генераторе) и проверку повтора `exposure_areas` из ledger;
  - `_filter_reask_violations` фильтрует по `reask_exposure_area`; тумблер в UI реально работает;
  - тест: on → re-ask, off → сцена принимается.

- [x] **1.4. Negative: конфликт ремонтов**
  - файлы: `converter/layer_repair.py`
  - сравнение по целым словам (`\b...\b`), не подстрока;
  - защита `BASE_NEGATIVE` от positive-фильтра;
  - порядок «сначала contradictions, потом specificity» (или не удалять добавленные `clothed/fabric`);
  - тесты: `text` при `texture`, `clothed` при `unclothed`, `fabric`; нет `negative_template`.

- [x] **1.5. `slots_from_name`**
  - файл: `converter/slot_dedup.py`
  - `place`/`action` для `len(parts) >= 2`;
  - тест: `0007_maid_kitchen` → place=kitchen, `is_complete()` True; continue-дедуп работает.

- [x] **1.6. Пустой ответ LLM**
  - файлы: `converter/layer_repair.py`, `converter/pipeline.py`
  - early-return `""` в `repair_positive_layers` при пустом описании; `finalize_scene` не фабрикует;
  - pipeline не принимает пустой refine как валидный;
  - тест: `repair_positive_layers("", profile) == ""`; пустой ответ не пишет синтетическую сцену.

- [x] **1.7. Сброс генератора**
  - файл: `converter/generator_runner.py`
  - `reset()`: `request_stop()` → дождаться/отменить future (timeout) → новый state;
  - не очищать stop-event до завершения старого воркера; токен поколения;
  - тест: активный воркер + reset → старый future завершён/отменён, новый не в очереди.

- [x] **1.8. Глобальные `_JOB`/`_PENDING`**
  - файлы: `ui_editor.py`, `README.md`
  - `_PENDING.clear()` и сброс `_JOB` при смене `editor_source`;
  - хранить `namespace` в diff и проверять при accept;
  - README: явный single-user режим; полная session-изоляция — позже;
  - тест: смена файла с pending очищает `_PENDING`; чужой diff нельзя применить.

---

## 3. Этап 2 — P1: серьёзные проблемы (2.1–2.18)

- [x] **2.1** CLI Ctrl+C: SIGINT/`KeyboardInterrupt` → `request_stop()`, дождаться воркера — `main.py`.
- [x] **2.2** Минимальный busy-гейт между конвертером/генератором/редактором/чатом (не выгружать модель активного прогона, блокировать параллельный старт) — `llm_client.py`, `ui_*`, `generator_runner.py`.
- [x] **2.3** Hot-reload: `st.rerun()` после reload или динамический `profiles_module.PROFILES` — `app.py`.
- [x] **2.4** Единое чтение файлов: `utf-8-sig`/BOM для JSON, `cp1251` fallback для TXT через `loaders` — `app.py`.
- [x] **2.5** `check_world_coherence`: реализовать порог strong vocabulary или убрать ложный комментарий; детерминированный tie-break в `infer_world` — `converter/rules.py`.
- [x] **2.6** Шаблоны для modern/historical/post-apocalyptic **или** убрать обещания из README/WORLD; выровнять docstring и место вызова — `converter/layer_repair.py`, `converter/pipeline.py`, `README.md`.
- [x] **2.7** `_trim_description` защищает environment/light/gaze/shot/style; режет декоративные детали/style — `converter/layer_repair.py`.
- [x] **2.8** Единый формат violations (dict/структура) для accepted/best; не смешивать soft и filtered в `failed_checks` — `generator_runner.py`, `ui_generator.py`.
- [x] **2.9** Финальный best-verify с теми же аргументами, что в цикле — `generator_runner.py`.
- [x] **2.10** Appearance-слова: whitelist контекстов или только сегменты субъекта (`old wooden door`, `short skirt`, `tall windows`, `thin straps` не трогать) — `converter/rules.py`, `converter/preprocessing.py`.
- [x] **2.11** Multiline NEGATIVE и маркеры в одной строке в парсере — `converter/response_parser.py`.
- [x] **2.12** Нормализация `{subject}`, `{scene}`, `{concept}` в любом месте; почистить `PLACEHOLDERS` (`"{ scientist}"`) — `converter/preprocessing.py`.
- [x] **2.13** Промпты:
  - убрать `optional` в `base_system` rule 2;
  - переформулировать `generator` rule 8;
  - skeleton style по профилю (не photorealistic для `anime_booru`);
  - выровнять счётчики меток до 7 (`six labels` в user message, `three labels` в pipeline);
  - согласовать `Random exposure is allowed` в NSFW `compact_overlay`;
  - обновить JSON-fallback `DEFAULT_BASE_SYSTEM` на маркерный протокол;
  - файлы: `config/prompts/*`, `converter/profiles.py`, `converter/generator_runner.py`, `converter/pipeline.py`.
- [x] **2.14** Выровнять `prompt_tweaks.DEFAULTS` с `config/prompt_tweaks.json` (или явно описать reset) — `converter/prompt_tweaks.py`, `config/prompt_tweaks.json`.
- [x] **2.15** Русские маркеры в `_theme_requires_override` («всегда в», «одна комната», «одно место», «только в») — `converter/generator_runner.py`.
- [x] **2.16** Удалить дубликат `"man"` в `BANNED_INFLECTIONS`; включить проверку repeated-key в ruff — `converter/rules.py`, `pyproject.toml`.
- [x] **2.17** `eval_prompt`: fallback `load_config` без `config.json`, читать cfg один раз, нормализовать `_`/`-` в метриках; `eval_compare`: дефолт temp 0.2/«—» — `tools/eval_prompt.py`, `tools/eval_compare.py`.
- [x] **2.18** Тесты:
  - `AppTest` не должен ставить реальный file sink (env-флаг или monkeypatch `logger.add`);
  - smoke-тест устойчив к `ui_redesign=false`;
  - разбить `test_converter.py` по модулям;
  - расширить ruff (F401/F841/repeated-key), матрица Python/OS;
  - файлы: `tests/conftest.py`, `tests/test_ui_smoke.py`, `tests/`, `.github/workflows/ci.yml`.

---

## 4. Этап 3 — P2: мелкие, README, безопасность (3.x, 4.x, 5.x)

### 4.1. Код

- [x] `LMStudioClient`: использовать `self.base_url` для `base_url=f"{self.base_url}/v1"`.
- [x] Чат: финализировать `stats` при раннем «Стоп» (в `finally`/закрывать генератор).
- [x] `_parse_params_b`: не возвращать 7.0 для неизвестных моделей; явный `None`/0 и корректное сопоставление.
- [x] Пресеты: сузить `qwen2/qwen3`, заменить подстрочный exclude `"vl"` на границы; документировать порядок пресетов.
- [x] `max_scene_number`/name pattern: поддержать 5+ цифр; тесты.
- [x] `config.example.json`: добавить `reask_*`, выровнять URL с `DEFAULT_CONFIG`.
- [x] `sanitize_negative`: при обрезке к `max_tags` сохранять scene-specific теги (не только базовые).
- [x] `export_subset`: атомарная запись; TXT с именами сцен.
- [x] Редактор: после Save сохранять undo/selection (обновлять `editor_source` или сравнивать содержимое, а не mtime).
- [x] `check_file`: инкрементальный кэш по сценам и версии rules вместо хэша всего файла.
- [x] `append_scene_to_output`: JSONL-журнал + компакция (см. P3).
- [x] Убрать дубли/мёртвый код: лишний `asyncio.run`, повторный `infer_world`, дублирующий `if "chat_stats"`, мёртвые `used_names`/`base_negative`, `if not outfits_used` после `=[]`.
- [x] `run.bat` (venv/установка или документация), `ui_components.BUILD`, fallback для `THEME_CSS`.
- [x] `.gitignore` docs: задокументировать осознанное исключение или добавить отдельный механизм.
- [x] CI: матрица Python (3.10/3.12/3.14 или 3.11+3.14), Windows + Ubuntu, расширить ruff.
- [x] Валидатор: `NNN_theme_location_action` → `NNNN_theme_location_action`.
- [x] `normalize_name`: docstring `NNN_theme` → `NNNN_theme`, убрать дубль `into`, прокомментировать `"{ scientist}"`.

### 4.2. Безопасность

- [x] `save_config` — права 600 на POSIX.
- [x] Не логировать фрагменты наряда (или редактировать их).
- [x] В `eval_prompt` нейтральные дефолты вместо откровенного `--comment`.

### 4.3. README

- [x] Таблица пресетов: 13 строк, добавить Mistral NeMo, Qwen Instruct 3.8.
- [x] Номера слоёв: spatial — 7, shot/style — 8.
- [x] Правило outfit: скан до 5 сегментов, а не только первый.
- [x] «до 8 тегов» вместо «до 10», fallback base negative 11 vs active 8.
- [x] Дерево проекта: `sdxl-prompt-studio/`, добавить `layer_repair.py`, `prompt_tweaks.py`, `ui_components.py`, `tools/`, `assets/`.
- [x] `_sampling_for` комментарий: `0.6` для gemma-dense.
- [x] Environment/light: фактическое поведение обрезки.
- [x] Логи: фрагменты наряда в WARNING.
- [x] WORLD: только fantasy/cyberpunk.
- [x] Fallback: очищенный вход vs синтетическая сцена.
- [x] Re-ask default: UI «1 — один повтор (по умолчанию)» vs `rules.json=2`.

---

## 5. Этап 4 — P3: производительность, архитектура, функции

### 5.1. Производительность

- [x] JSONL-журнал + периодическая компакция вместо перезаписи всего JSON на сцену.
- [x] Инкрементальная валидация редактора по `(name, positive, negative, версия rules)`.
- [x] Один переиспользуемый event loop/HTTP-клиент; кэш native `/api/v1/models` с TTL внутри клиента.
- [x] Low-VRAM пресеты/предупреждение для 11 ГБ (ctx > 4096).
- [x] `schema_version` и `_source` в sidecar, чтобы метрики переживали перезапуск.
- [x] Заменить подстрочные эвристики (`text/texture`, `vl`, appearance) на токенные границы/whitelist.
- [x] Единый источник скелетона (`_structure_block`) и параметризация стиля по профилю.

### 5.2. Архитектура

- [ ] (отложено по решению пользователя: single-user) Полная session-изоляция (`_JOB`, `_PENDING`, `_CHAT_JOB`, состояние генератора) — после минимального фикса 1.8, отдельным этапом.
- [x] Версионирование промптов/история.

### 5.3. Новые функции (по приоритету)

1. [x] Интеграция Forge/A1111/ComfyUI API (генерация изображения из редактора/превью, подстановка `{prompt}`).
2. [x] Реестр LoRA/триггеров (библиотека trigger-words, опционально возвращать в промпт).
3. [x] CLIP-токенизация и подсчёт 75-токенных чанков SDXL.
4. [x] Библиотека subject-пресетов + версионирование.
5. [x] Дедуп на эмбеддингах вместо difflib.
6. [x] Стоп/dry-run переобработки редактора; undo, переживающий сохранение.
7. [x] Экспорт CSV, per-scene TXT с именами, positive-only; headless REST + Docker.
8. [x] i18n русских маркеров/eye-contact.
9. [x] Eval-матрица `tools/eval_matrix.py` (модель × температура × layer-mode).

---

## 6. Порядок выполнения и Definition of Done

1. Этап 0 → P0 (1.1–1.8) с тестами; после каждого фикса полный `pytest`.
2. P1 (2.1–2.18); отдельно проверить, что тумблер Exposure area в конвертере реально влияет на re-ask.
3. P2 — мелкие, README, безопасность.
4. P3 — JSONL/кэши/event loop, затем функции.

**Definition of Done:**

- [x] Все существующие тесты + новые регрессионные зелёные; `ruff` без новых предупреждений.
- [x] Нет падений/зависаний редактора и чата.
- [x] Пустой ответ не создаёт синтетических сцен.
- [x] `text` не удаляется из negative; `clothed/fabric` не конфликтуют с contradictions.
- [x] 2-словные имена дают полные слоты; continue-дедуп работает.
- [x] Converter Exposure area работает (on → re-ask, off → accept).
- [x] Промпты без противоречий; README соответствует коду.
- [ ] CI зелёный; после расширения — на Windows и Linux. (локально Windows: 448 passed, ruff clean; Linux/CI — после push ветки fix/audit1)