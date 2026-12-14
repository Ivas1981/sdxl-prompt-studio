# SDXL Prompt Studio

Веб-приложение для автоматической обработки, исправления и улучшения промптов для Stable Diffusion XL через локальные LLM-модели в LM Studio.

## Установка

```bash
pip install -r requirements.txt
```

На Windows можно запустить `run.bat`: он создаст `.venv`, установит зависимости и
запустит Streamlit.

`config.json` — локальный файл с URL/ключом LM Studio и выбранной моделью; он исключён
из git. Шаблон лежит в `config.example.json`. URL/ключ/модель можно переопределить
переменными окружения `LMSTUDIO_URL`, `LMSTUDIO_API_KEY`, `LMSTUDIO_MODEL`,
`LMSTUDIO_PROFILE`, `LMSTUDIO_MAX_CONCURRENCY`. Флаг `ui_redesign` в `config.json`
включает новый sidebar-интерфейс; `false` возвращает классические вкладки.

## Безопасность

- `config.json` содержит URL и API-ключ LM Studio в открытом виде. Файл в `.gitignore`,
  но если он попал в сеть/бэкап — смените ключ.
- LM Studio по умолчанию слушает HTTP без TLS; ключ и промпты идут по сети в открытом
  виде. Для удалённого сервера используйте VPN/SSH-туннель или HTTPS-прокси.
- Не публикуйте `config.json`, `outputs/`, `logs/`, `Test/`, `Docs/`, `spec/`,
  `audit*.md`, `fix_plan*.md` в публичных репозиториях.

## Запуск

### Графический интерфейс
```bash
streamlit run app.py
```

### Командная строка
```bash
python main.py --input test.json --output result.json
python main.py --input path/to/txt_folder --concurrency 3   # двухфазный конвейер
python main.py -g --count 10                          # генератор сцен
```

## Параллельная обработка и вспомогательные функции

- **Двухфазный конвейер конвертера** (`--concurrency N` или «Настройки → Параллельные запросы»):
  N ответов модели запрашиваются параллельно, пост-обработка (валидация, ремонт слоёв,
  ledger-дедуп, запись) идёт строго по порядку сцен — результат идентичен
  последовательному. Выигрыш ограничен сериализацией инференса на GPU (~1.3–1.8×).
- **Dry-run проверка** (кнопка «Проверить без LLM» во вкладке «Конвертер») — детерминированная
  валидация входных сцен без расхода времени генерации.
- **Undo в редакторе** — «↩ Отменить» откатывает «Исправить/Исправить все/Перенумеровать»,
  применение переобработки и Raw-JSON (глубина 50), стек сбрасывается при смене файла.
- **Поиск в редакторе** — подстрока по имени/positive/negative, работает вместе с фильтром
  «только с нарушениями»; новая выборка сбрасывает пагинацию.
- **Подсказка о незавершённой генерации** — при новой генерации в существующий файл
  «Генератор» покажет, сколько сцен уже в файле, и предложит включить «Продолжить».
- **Кнопка «Стоп» в чате работает** — стрим идёт в фоновом потоке, фрагмент обновляет
  текст раз в секунду; отправка нового сообщения во время генерации блокируется.
- **Один пользователь (single-user)** — глобальные `_JOB`/`_PENDING`/`_CHAT_JOB` и состояние
  генератора общие на процесс; одновременно может идти только один LLM-прогон (busy-гейт
  `converter/activity.py`). При смене файла в редакторе pending-диффы и активная
  переобработка сбрасываются; полная session-изоляция — отдельный этап.

## Архитектура

```
sdxl-prompt-studio/
├── app.py                  # Streamlit UI (разделы: Конвертер / Генератор сцен / Чат / Редактор / Правила / Настройки)
├── main.py                 # CLI: конвертер + --generate
├── ui_components.py        # Тема и общие UI-компоненты
├── ui_editor.py            # Вкладка «Редактор» (таблица/Raw, reprocess, экспорт)
├── ui_generator.py         # Вкладка «Генератор»
├── ui_chat.py              # Вкладка «Чат» (streaming)
├── config_manager.py       # config.json
├── presets.json            # Пресеты моделей
├── profiles.json           # Профили стилей
├── assets/theme.css        # CSS темы
├── tools/                  # eval_prompt.py, eval_compare.py
├── config/
│   ├── rules.json          # Запрещённые слова, абстракции, лимиты длины
│   ├── prompt_tweaks.json  # Флаги экспериментов над промптом
│   └── prompts/            # base_system.txt, generator.txt + defaults/
├── converter/
│   ├── schema.py           # Pydantic модели
│   ├── rules.py            # Жёсткие правила + проверки (единый источник лимитов)
│   ├── preprocessing.py    # Плейсхолдеры, LoRA, веса, санитизация, лимиты
│   ├── layer_repair.py     # Детерминированный ремонт слоёв, negative, WORLD
│   ├── loaders.py          # Загрузка JSON/TXT (UTF-8 BOM / cp1251)
│   ├── response_parser.py  # Маркерный разбор ответа NAME/ROLE/WORLD/ACTION/PLACE/POSITIVE/NEGATIVE
│   ├── llm_client.py       # LM Studio API
│   ├── preset_manager.py   # Выбор пресетов
│   ├── profiles.py         # Сборка промптов (base + overlay + comment)
│   ├── prompt_tweaks.py    # Чтение флагов prompt_tweaks.json
│   ├── activity.py         # Busy-гейт между вкладками и защита активной модели
│   ├── verification.py     # Верификация
│   ├── slot_dedup.py       # Дедуп сцен генератора
│   ├── generator_runner.py # Генератор сцен (слоты, дедуп, превью)
│   ├── editor_logic.py     # Логика редактора (проверки, фиксы, экспорт)
│   ├── writer.py           # Атомарная запись, progress по output, collisions
│   └── pipeline.py         # Оркестрация: process_scenes / refine_scene
├── outputs/                # Результаты (+ .progress.json для resume)
├── logs/                   # logs/app.log (ротация 7 дней)
└── tests/                  # Тесты (разбиты по модулям)
```

## Пресеты моделей

| Пресет | Модели | Temp | Top P | Structured |
|--------|--------|------|-------|------------|
| Qwen Instruct | qwen2.5/3.x/3.5/3.8 Instruct 7B+ | 0.5 | 0.8 | ✅ |
| Qwen VL | qwen2.5-vl, qwen3-vl, qwen3.5-vl | 0.5 | 0.8 | ✅ |
| Qwen Small | qwen2.5/qwen3/3.5 4B, ling-3.0-tiny | 0.4 | 0.8 | ❌ |
| Gemma Dense | gemma-3/4 12B Instruct | 0.6 | 0.95 | ✅ |
| Gemma Small | gemma-3 4B Instruct | 0.6 | 0.95 | ✅ |
| Gemma Thinking | gemma-3/4 12B Thinking | 0.6 | 0.95 | ✅ |
| Mistral NeMo | Mistral NeMo 12B Instruct | 0.7 | 0.9 | ❌ |
| Ministral Instruct | ministral-3 8B/14B Instruct | 0.2 | 1.0 | ✅ |
| Ministral 8B Reasoning | ministral-3 8B Reasoning | 0.5 | 0.95 | ✅ |
| Ministral 14B Reasoning | ministral-3 14B Reasoning | 0.7 | 0.95 | ✅ |
| Llama VL | llama, joycaption | 0.5 | 0.9 | ❌ |
| Hybrid MoE | hy-mt2-30b (translation) | 0.5 | 1.0 | ✅ |
| Generic | fallback | 0.5 | 0.9 | ✅ |

Порядок пресетов в `presets.json` значим: побеждает первый подходящий пресет с достаточным
`min_params_b` (reasoning/thinking-варианты идут раньше базовых, `generic` — последний).
Неизвестный размер модели (`0.0` из `_parse_params_b`) размерным фильтром не отсекается;
известный размер ниже порога — отсекается.

Вкладка «Настройки»: при выборе модели в комбобоксе автоматически выбирается её
рекомендуемый пресет (`preset_selector` переставляется заново), а при смене пресета —
вручную или из-за новой модели — переписываются значения полей «Параметры загрузки»
(Context Length, Flash Attention) и «Параметры сэмплинга» (Temperature, Top P, Top K,
Repeat penalty, Presence penalty, Max tokens).
Это необходимо, потому что Streamlit держит состояние именованных виджетов и игнорирует
`value=` при повторном рендере: без перезаписи ключей поля оставались бы с цифрами прежнего
пресета и затирали параметры выбранного. Ручные правки слайдеров сохраняются до следующей
смены пресета или модели (`app._resolve_selected_preset` + `app._apply_preset_widget_state`).

Реальный запрос к модели использует **маркерный протокол** (`NAME: / ROLE: / WORLD: / ACTION: / PLACE: / POSITIVE: / NEGATIVE:`), а не
structured output — он надёжнее работает на моделях до 7B. Structured output остаётся доступен в
клиенте, но конвертер и генератор его не используют.

## Жёсткие правила (hard rules)

1. Positive начинается строго с `{prompt}, `
2. Глобальный бан (любой сегмент промпта): young, teen (safety — возраст Minor'ов
   не задаётся текстом никогда), asian, european, african, caucasian, latino. Внешность
   (blonde, slim, tall, old…) и person-слова (woman, man, girl…) — не глобальный бан,
   а правило зоны субъекта (п. 8)
3. Абстракции: atmospheric, mysterious, ethereal, cinematic mood, neon lighting
4. Профиль NSFW: обнажение обязательно и требует бытового (не драматического) повода,
   названного в той же фразе, что и смещение одежды. Пример: `strap slipped off one shoulder
   while reaching upward`. Полная одежда в NSFW — отклонение.
5. Одежда не повторяется между сценами: повтор наряда из `OUTFITS ALREADY USED` — отклонение.
   Наряд ищется в первых пяти сегментах после `{prompt}, ` (gaze-сегменты пропускаются) и
   распознаётся только если сегмент действительно описывает одежду (словарь `GARMENT_WORDS`
   в `converter/slot_dedup.py`): сцена, которая начинается со взгляда
   (`direct eye contact with viewer, ...`), наряда не объявляет и ложно дубликоваться не может.
6. Negative — не копия базового списка: минимум 2–4 тега, противоположных именно этой сцене
7. Имена: `NNNN_theme_location_action`, латиница, нижний регистр. Имя входа повторяется
   дословно, только если оно уже каноничное (`NNNN_[a-z0-9_]+`); «мусорное» имя источника
   (например, стем TXT-файла `civitai_prompt_pos_20`) в имя не попадает — тема собирается
   из распознанных ROLE/PLACE/ACTION (`slot_dedup.name_theme_from_slots`)
8. Positive не описывает внешность субъекта (возраст, телосложение, цвет кожи/глаз/волос,
   причёска) — это даёт placeholder; волосы и макияж в промпте не нужны. Правило
   применяется к **зоне субъекта**: person-слова (`SUBJECT_IDENTITY_WORDS`) вычищаются
   из первого сегмента после `{prompt}, `, внешность (`SUBJECT_APPEARANCE_WORDS`) — из
   всех сегментов до первого маркера второстепенной зоны («on background», «behind»,
   «in the distance»; `SECONDARY_ZONE_RE`). Всё после маркера — второстепенные персонажи,
   их внешность допустима: «a blonde with a rifle standing on background» сохраняется.
   «man in torn clothing» в слоте субъекта превращается в «in torn clothing».
   Если appearance-слово определяет объект или одежду, а не субъекта, оно сохраняется:
   «old wooden door», «short skirt», «tall windows», «thin straps» не портятся.

## Эксперименты с промптом генератора

Все изменения промпта и сэмплинга вынесены во флаги `config/prompt_tweaks.json`
(читаются в рантайме; значения по умолчанию в `converter/prompt_tweaks.py` совпадают
с поставленным файлом: `overlay_position=start`, `profile_contract_line=true`, поэтому
удаление файла или `reset()` сохраняют текущее поведение):

| Флаг | Значения | Что делает |
|---|---|---|
| `temperature` | `null` / число / `"preset"` | Перекрывает температуру UI: `null` — как просит пользователь, число — всегда такая, `"preset"` — из пресета модели |
| `repeat_penalty` | `null` / число | Перекрывает repeat_penalty пресета |
| `overlay_position` | `start` / `end` | Где ставить оверлей профиля: перед правилами (по умолчанию) или после всех правил |
| `profile_contract_line` | `bool` | Одна строка `PROFILE=nsfw \| MUST HAVE: ... \| layers in order: ...` в начало промпта (по умолчанию включена) |
| `layer_template` | `bool` | Шаблон-заполнилка восьми слоёв вместо прозы |
| `self_check_line` | `bool` | Просит модель выдать `CHECK: clothing=1 ... style=1` |
| `static_dynamic_split` | `bool` | Контекст прогона (`ALREADY USED`, `OUTFITS`, `LOCATIONS`) переносится из system в user-сообщение |

Замер эффекта (10 сцен, профиль NSFW, модель `gemma4-12b-uncensored-hauhaucs-1m`):

| Конфигурация | style % | shot % | противоречия в negative |
|---|---|---|---|
| как было (temp 0.8, оверлей в конце, 16 правил) | 30 | 100 | 5 |
| + оверлей в начале и контракт (temp 0.8, 16 правил) | 40 | 80 | 0 |
| + шаблон и CHECK-строка | 10 | 90 | 1 |
| + split статика/динамика | 10 | 80 | 2 |
| 9 правил вместо 16 (оверлей в начале, контракт) | 40 | 80 | 1 |
| 9 правил + «стиль одним словом» | 40 | 90 | 0 |
| + срез лимита описания 400 → 340 | 10 | 30 | 1 |
| `retry_once` вместо `soft` (6 ретраев из 10) | 50 | 70 | 3 |

Рабочими оказались `overlay_position=start` и `profile_contract_line` — они и включены.
Температура (0.25 против 0.8), шаблон слоёв с CHECK-строкой, split статика/динамика и
срез лимита описания на style % не повлияли или сделали хуже, поэтому всё это выключено,
лимит возвращён к 400. CHECK-строка к тому же заполняется «все единицы» в 10 из 10 случаев.
Диета правил (16 → 9) на style % тоже не повлияла, но убрала из промпта ложное обещание про
«rejection» отсутствующих слоёв и уменьшила его с 8.0 КБ до 7.6 КБ.

Режим `layer_check_mode=retry_once` (одна повторная попытка на сцену с пропущенным слоем)
замерен отдельно: style стало 50% против 40%, но shot упало 90 → 70, intimate 100 → 80,
противоречия в negative 0 → 3, а время выросло со 135 до 208 с на сцену — 6 сцен из 10
ушли на ретрай. Ретрай не лечит пропуск слоя, поэтому режим по умолчанию остаётся `soft`
(расхождение видно в отчёте, сцена не отклоняется). Замеряется без правки `rules.json`
флагом стенда `--layer-mode`.

### Результаты короткого prompt-прохода

Текущие `config/prompts/*.txt` переписаны в компактный контракт: без готового примера сцены,
с явным литеральным `{prompt}, `, обязательными gaze/spatial/shot/style и без длинных
аналитических абзацев. Для 4B-модели дополнительно включён детерминированный ремонт дешёвых
слоёв (`converter/layer_repair.py`), чтобы не тратить 3 локальных inference на пропущенный
`medium shot`.

Замер на `qwen3.5-4b-uncensored-hauhaucs-aggressive` (NSFW): старый длинный prompt
потратил ~831 с на 5 сцен и дал 2–3 blocking; компактный prompt + repair — ~87 с
на 3 сцены, 0 blocking, 100% spatial / shot / style.

NSFW-проверка теперь включает грудь, ягодицы, лобок/вульву/вагину и анус; `upper chest`,
`collarbone`, `shoulder`, `midriff` и `thigh` сами по себе не считаются обнажением.
Способ обнажения (strap_slip, fastening_open, neckline_lowered, pulled_aside, torn_seam,
wet_fabric) и зона отслеживаются в ledger и не должны повторяться.

На `gemma-3-12b-it-ultra-uncensored-heretic` (5 сцен, temp 0.2) итоговый вариант дал:
100% spatial / shot / style, 100% exposure / intimate, 0 blocking, 0 soft,
0 negative contradictions, 0 negative-only-base. Зоны распределились как
breasts / buttocks / pubic / vagina / multiple, а не «только грудь».
Среднее время — 24 с/сцена; при `temperature=0.1` gemma чаще повторяет сцены,
при `0.2` стабильнее; UI/CLI по умолчанию используют 0.2.

**Про шум:** на 10 сценах style % сильно плавает — один и тот же набор флагов давал и 40,
и 70. Поэтому разница между соседними строками таблицы в пределах 20 пунктов не является
доказательством; достоверно различаются только большие эффекты (противоречия в negative
5 → 0, падение shot 90 → 30 при срезе лимита и рост времени 135 → 208 с на ретраях).
Свести все замеры в одну таблицу с колонкой режима слоёв: `python tools/eval_compare.py`.

### Реализованный план улучшений

- Append в существующий output больше не сохраняет старые `0001_*` имена: новые сцены нумеруются
  после максимального существующего номера, коллизии устраняются через `used_names`.
- Имя сцены и ROLE считаются авторитетными: входное имя сохраняется, для генератора —
  `NAME` модели. Positive переписывается под ROLE/WORLD; исходное имя хранится в
  `_source.original_name`.
- Environment и light стали обязательными слоями с блокирующими проверками
  `missing_environment` / `missing_light`. При обрезке длины `_trim_description` сохраняет
  environment, light, gaze, shot, spatial и style, а сокращает декоративные детали.
- Лимит positive поднят до 300–600 символов. Целевая зона — 420–520; качество, а не длина,
  остаётся критерием.
- Negative сокращён до 8 базовых тегов + scene-specific; лимиты 8–20.
- Добавлены `positive_structure`-блоки: layered / booru_tags / hybrid; color/mood/camera angle
  остаются опциональными по профилю.
- Добавлен WORLD (`fantasy`/`cyberpunk`/`modern`/`historical`/`post-apocalyptic`/...).
  Если input смешивает миры с сильной лексикой чужого мира, ROLE/NAME сохраняются, а
  clothing/location/light переписываются шаблоном нужного мира (шаблоны есть для всех
  пяти миров). Одиночное неоднозначное слово (например, `neon` в modern-сцене) конфликтом
  не считается.
- ETA теперь считается по последним 10 сценам (median), отдельно учитываются загрузка модели,
  текущая сцена и skipped/re-ask; конвертер больше не использует только статическую оценку.
- `layer_repair` больше не вставляет фиксированную фразу обнажения: зоны/методы выбираются
  из свободных и отслеживаются в ledger.
- ETA в конвертере и генераторе считается по последним 10 фактическим длительностям сцен;
  skipped/re-ask учитываются, загрузка модели показывается отдельно.

Контрольный прогон после внедрения плана на `gemma-3-12b-it-ultra-uncensored-heretic`:
3 сцены, 0 blocking / 0 soft, 100% spatial / shot / style / exposure / intimate,
средняя длина positive 351 символ, 1 reask. Имена теперь содержат слова из финального content.
- `<lora:...>`, trigger words и веса `(word:1.2)` по-прежнему удаляются: на выходе чистый
  SDXL prompt без frontend-синтаксиса.

Повторить замер:

```bash
python tools/eval_prompt.py --model gemma-3-12b-it-ultra-uncensored-heretic --count 10 --tag my_change
python tools/eval_prompt.py --tag my_change --report-only   # пересчёт отчёта без генерации
python tools/eval_prompt.py --layer-mode retry_once --tag my_change  # режим слоёв без правки rules.json
python tools/eval_compare.py                                # свести все замеры в одну таблицу
```

Отчёт пишется в `outputs/eval_<tag>.report.json`, сцены — в `outputs/eval_<tag>.json`;
`outputs/generated.json` не затрагивается. `tools/eval_compare.py` собирает все
`outputs/eval_*.report.json` в `outputs/eval_comparison.txt` (он перезаписывается, порядок —
по времени замера). temperature и repeat_penalty из отчёта попадают в столбец `config`
отдельной подписью, а не в список флагов.

## Генератор сцен

Генератор (`converter/generator_runner.py`) изобретает сцены с нуля и проверяет их теми же
правилами, что и конвертер: плейсхолдер, бан-слова, длины, eye contact, имя плюс слои
(spatial / shot / style), специфичность negative и уникальность наряда.

- На старте прогона в лог пишется строка `Generator start: profile=..., count=..., themes=..., comment=...`
  — без неё нельзя было отличить прогон с комментарием от прогона без.
- `USER COMMENT` подставляется в системный промпт как равноправный раздел, после оверлея
  профиля (раньше комментарий мог конфликтовать с правилом и молча проигрывать).
- Наряды принятых сцен копятся в `outputs/<name>.slots.json` (поле `outfit`) и попадают в
  промпт как `OUTFITS ALREADY USED`; повтор наряда (`outfit_repeat`) отклоняется.
- При повторе попытки (`VIOLATIONS TO FIX`) причина отказа передаётся модели целиком
  (тип + расшифровка), и в `user_message` попадает отклонённый вариант ответа:
  `YOUR REJECTED OUTPUT (fix it, do not repeat it)` — раньше модель знала, что упустила,
  но не видела своего текста и повторяла ту же ошибку.
- Конвертер: `converter/pipeline.py::build_reask_user_message` (re-ask в `refine_scene`),
  редактор: `ui_editor.py` «Переобработать» передаёт `previous_positive/previous_negative`.

Прогон с комментарием на профиле NSFW:

```bash
# в UI: «Генератор сцен» → профиль NSFW → поле «Дополнительное указание»
```

## Лимиты длины

| Параметр | Значение | Настройка |
|---|---|---|
| Длина описания positive (без `{prompt}, `) | 300–600 символов (`rules.json`); встроенный откат при удалении файла — 180–300 | `config/rules.json` → `positive_min_chars` / `positive_max_chars` |
| Количество тегов negative | 8–20 (`rules.json`, 8 базовых тегов); встроенный откат — 10–20 и 11 базовых тегов | `config/rules.json` → `negative_min_tags` / `negative_max_tags` |
| Повторные запросы (re-ask) | `max_reask_attempts`: в поставленном `rules.json` — 2; встроенный откат — 1 | «Правила → Повторный запрос» / `config/rules.json` |

### Слои positive

Positive начинается с `{prompt}, `, затем обязательная роль/профессия и слои в порядке
(описано в `config/prompts/base_system.txt` и `generator.txt`):

| # | Слой |
|---|---|
| 1 | `[ROLE/profession]` — роль авторитетна и должна быть в positive |
| 2 | `[clothing and its current state]` + exposure |
| 3 | `[action or pose]` |
| 4 | `[environment/location]` |
| 5 | `[concrete light sources and direction]` |
| 6 | `[gaze direction and eye contact]` — без него промпт невалиден |
| 7 | `[spatial relationship]` — где субъект относительно объектов |
| 8 | `[shot type and lens]` + `[visual style]` (style по профилю: у `anime_booru` — `anime`, не `photorealistic`) |

Слои `[hair and makeup]`, `[composition]` и `[colour palette]` убраны: внешность даёт
placeholder `{prompt}`, палитра выводится из описания света.

Проверки слоёв в `converter/rules.py`:

- слой 4 (environment) — blocking `missing_environment`;
- слой 5 (light) — blocking `missing_light`;
- слой 6 (gaze) — blocking `no_eye_contact`;
- слой 7 (spatial) и слой 8 (shot/style) — `missing_spatial_layer`, `missing_shot_layer`,
  `missing_style_layer`, с оговоркой по режиму `config/rules.json` → `layer_check_mode`:

| Режим | Поведение |
|---|---|
| `soft` (по умолчанию) | Нарушение показывается в отчёте/превью и в логе, но сцена не отклоняется и не тратит попытки |
| `retry_once` | Один дополнительный запрос с `VIOLATIONS TO FIX`, дальше сцена принимается |
| `strict` | Как любое другое правило: отклонять, пока не кончатся попытки |

Режим `soft` выбран замером: в прогоне 14.10 (10 сцен, модель в профиле NSFW) ни одна
сцена не содержала слоя стиля ни в одной из трёх попыток — правило выполнялось в 0 из 10
случаев, а каждый прогон тратил ~50 с на сцену вместо ~17 с. Профили, которые запрещают
lens-жаргон (`sdxl_base`, `anime_booru`), должны содержать слой типа кадра (`medium shot`,
`upper body`, `foreground`), но не `lens`/`aperture` — иначе это тоже нарушение.

Санитизация positive обрезает слишком длинное описание на границе слоя (запятая/пробел);
префикс `{prompt}, ` не считается. Санитизация negative убирает запрещённые слова (включая
фразы вида `black hair` и форм вида `1girl`), абстракции и quality-filler, а если после
чистки тегов меньше минимума — добивает базовый список качества до `negative_min_tags`
(8 тегов в поставленном `rules.json`; 10 — во встроенном откате). При обрезке до
`negative_max_tags` сохраняются scene-specific теги, а не только базовые.

Если ответ LLM пустой или вырожденный, синтетическая сцена не фабрикуется: `repair_positive_layers`
возвращает пустую строку, `finalize_scene` — `("", "")`. Слишком короткий разобранный positive
(меньше 3 слов) по-прежнему заменяется очищенным входным промптом; полностью пустой ответ
LLM даёт пустой результат с нарушениями, а не выдуманные слои.

Лимиты можно менять в UI: **Настройки → Лимиты проверки**. Смена применяется после кнопки
«Перечитать» или перезапуска приложения.

Продолжение прерванного прогона: прогресс пишется в `outputs/.progress.json` и различается
парой (хеш сцен, имя выходного файла), поэтому один и тот же вход в другой output не
подхватывает чужой прогресс. Во вкладке «Конвертер» после загрузки того же входа появляется
предложение «Продолжить с места обрыва»; в CLI — флаг `--resume`. Запись output атомарная,
повреждённый JSON не перезаписывается молча.

## Валидация

```bash
pytest tests/
```

## Производительность, хранение и интеграции

- **JSONL-журнал вывода**: `append_scene_to_output` пишет новую сцену строкой в
  `outputs/<name>.json.journal.jsonl`, а базовый JSON компактится при создании и каждые
  20 строк. Читатели (`read_output`, редактор, `tools/eval_prompt.py`) объединяют базу и
  журнал; оборванная последняя строка журнала игнорируется. `write_output`/`reset_output`
  удаляют журнал.
- **Sidecar-метаданные**: `outputs/<name>.json.meta.json` хранит `schema_version`, `_source`
  и `failed_checks` сцен, чтобы метрики переживали перезапуск; `SlotLedger` пишет
  `schema_version` в `<name>.slots.json`.
- **Кэши и event loop**: `LMStudioClient` держит один `httpx.Client`, кэширует native
  `/api/v1/models` на 2 с (инвалидация при load/unload) и переиспользует HTTP-соединения;
  `converter/async_runner.py` переиспользует event loop на поток (генератор, редактор).
- **Инкрементальная проверка редактора**: кэш по `(name, positive, negative, версия rules)`
  перепроверяет только изменённую сцену; `clear_check_cache()` сбрасывает оба уровня.
- **Детерминированный дедуп**: `converter/semantic_dedup.py` — hashed-эмбеддинги
  (word/bigram/char-триграммы, cosine), гибрид с прежним `difflib`; не требует моделей.
- **CLIP-токены**: `converter/clip_tokens.py` — приблизительный подсчёт токенов и разбиение
  на 75-токенные чанки SDXL; счётчик показывается в редакторе.
- **Экспорт редактора**: JSON, TXT с именами сцен, CSV (`name,positive,negative`) и
  positive-only TXT; все файлы пишутся атомарно. Есть Dry-run выбранных сцен без LLM и
  кнопка остановки переобработки; undo сохраняется после Save.
- **Forge/A1111 и ComfyUI**: `converter/image_backends.py` (`/sdapi/v1/txt2img` и
  `/prompt` + `/history` + `/view`) с подстановкой `{prompt}`; кнопка в редакторе —
  «🎨 Сгенерировать изображение». Для ComfyUI нужен workflow в API-формате с `{{PROMPT}}`
  (и опционально `{{NEGATIVE}}`, `{{SEED}}`).
- **LoRA-реестр**: `converter/lora_registry.py` — JSON-библиотека LoRA/trigger-words
  (`config/lora_registry.json`, `add_lora`/`remove_lora`/`apply_triggers`); опционально
  возвращает триггеры в положительный промпт.
- **Subject-пресеты**: `converter/subject_presets.py` — версионируемая библиотека
  (`config/subject_presets.json`, `schema_version`, `revision`, история последних версий);
  используется в панели генерации изображения.
- **История промптов**: `converter/prompt_history.py` сохраняет снимки системных промптов
  при сохранении в «Правилах» (`outputs/prompt_history.json`, до 50 записей, повторы
  подряд пропускаются).
- **i18n**: русские директивы взгляда (`смотрит в камеру`, `взгляд в камеру`) входят в
  паттерны eye-contact; русские маркеры темы (`всегда в`, `только в`, …) включают
  theme override.
- **Low-VRAM**: при `Context Length > 4096` «Настройки» показывают предупреждение о
  11 ГБ VRAM.
- **Eval-матрица**: `python tools/eval_matrix.py --models m1,m2 --temperatures 0.2,0.5
  --layer-modes soft,retry_once --tag matrix` (и `--dry-list` для списка прогонов);
  `tools/eval_prompt.py --models ... --temperatures ...` запускает ту же матрицу
  подпроцессами.
- **Headless REST**: `python -m converter.rest_api --port 8099` — `GET /health` и
  `POST /validate` (детерминированный валидатор сцен без LLM).
- **Docker**: `Dockerfile` (`python:3.12-slim`, Streamlit на 8501). LM Studio на хосте
  доступен как `http://host.docker.internal:1234`.

## Логирование

- INFO: старт прогона (`Generator start: profile=..., comment=...`), события воркера
- WARNING: нарушения, которые не удалось исправить re-ask'ом
- ERROR: критические ошибки

Содержимое сгенерированных positive/negative в логи не пишется — только `name`, статусы,
счётчики и типы нарушений. Детали вроде `Outfit '…' repeats` (фрагменты наряда) в лог не
попадают. Файловый sink (`logs/app.log`, ротация 7 дней) ставит только
Streamlit-приложение (`app.py`); CLI (`main.py`) пишет только в stderr.
В тестах файловый sink отключается переменной `SDXL_DISABLE_FILE_LOG=1` (её выставляет
`tests/conftest.py`).

## Лицензия

MIT — см. [LICENSE](LICENSE).