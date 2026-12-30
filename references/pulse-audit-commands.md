# Повторная проверка от исходной четверти до FLAC

[Что именно проверено](pulse-checkpoint-20261230.md) · [Прежние проверки и восстановление версий](pulse-reproduction.md) · [Формат исходника и пары](native-pulse-check.md)

Запускайте команды из корня проекта в локальном окружении. Для повторного выделения ударных нужен интерпретатор с настроенной моделью. Используйте разрешённые оригиналы, прежнюю частоту и прежние контрольные суммы. Имена в примерах с `.local` обозначают личные файлы в настроенном рабочем каталоге. В аргументах укажите их полные пути. Для каждого нового варианта выделяйте отдельный выход. Сохраняйте итоговые значения в отсчётах, включая знак и отказы.

## Проверки без музыкальной библиотеки

```console
python -B -m tools.benchmark_source_pulses --suite tones
python -B -m tools.benchmark_pulse_choice
python -B -m tools.compare_pulse_windows
python -B -m tools.pulse_replay_inputs
python -B -m tools.review_failed_quarters
python -B -m tools.review_overlapping_guides
python -B -m tools.benchmark_native_contexts
python -B -m tools.review_context_controls
python -B -m tools.benchmark_search_boundary --detail
python -B -m tools.benchmark_attack_priority
python -B -m tools.benchmark_preflight_history
python -B -m tools.benchmark_deck_transport
python -B -m tools.benchmark_master_readback --details
python -B -m tools.benchmark_master_candidates --details
python -B -m tools.benchmark_pair_controls
python -B -m tools.benchmark_subdivision_path
python -B -m tools.benchmark_subdivision_previews
python -B -m tools.review_replay_disputes --report tools/pulse-disputes-v1.json.gz
python -B -m tools.separated_evidence tools/pulse-separated-archive-live-v1.json
python -B -m tools.separated_evidence tools/pulse-separated-holdout-live-v1.json
```

Первая команда запускает детектор на сигналах с известным положением. Остальные пересчитывают сравнения либо проверяют входные таблицы. Для `review_overlapping_guides` ненулевой код при сохранённых расхождениях ожидаем. Проверьте числа и координаты. Они не подтверждают новое выделение ударных. Для локального запуска всего набора используйте `python -B -m pytest -p no:cacheprovider -q` с настроенными аудиоинструментами, локальной моделью и предыдущей версией мастеринга. Проверьте перечень пропущенных тестов и причины. Для проверок старых версий нужен репозиторий с историей.

## Проверки с оригиналами

Карта `sources.local.json` связывает SHA-256 исходных файлов с именами файлов. Одна карта может содержать дополнительные записи. Для `benchmark_source_pulses` используется отдельная [карта фонов](pulse-reproduction.md) с ключами `b01` … `b26`. Для проверки переноса нужна ещё одна карта с хешами декодированных фрагментов.

```console
python -B -m tools.benchmark_source_pulses --suite all --sources original-beds.local.json
python -B -m tools.benchmark_separated_onsets --suite archive --sources sources.local.json --details
python -B -m tools.benchmark_separated_onsets --suite all --live --sources sources.local.json --details
python -B -m tools.benchmark_landmarks --suite rises --sources sources.local.json
python -B -m tools.benchmark_landmarks --suite texture --sources sources.local.json
python -B -m tools.benchmark_landmarks --suite builtin --sources sources.local.json
python -B -m tools.benchmark_landmarks --suite intervals --interval-details --sources sources.local.json
python -B -m tools.review_failed_quarters --sources sources.local.json --details
python -B -m tools.benchmark_native_contexts --sources sources.local.json --output contexts.local --save contexts.local.json
python -B -m tools.review_context_controls contexts.local context_controls.local --sources sources.local.json --save controls.local.json.gz
```

`archive` без `--live` восстанавливает стерео и использует сохранённый результат разделения. В режиме `--live` укажите `--suite development` для первых 122 сцен. Вторая серия стала материалом для настройки после сохранения результатов первого независимого запуска. Для следующей независимой серии предусмотрено `--suite blind`. Команда с `--suite all` включает все три серии. После первого запуска запишите версию, неудачные попытки и выборку до настройки. Не используйте эту же выборку повторно как независимую. В `--details` сравнивайте исходный метод, первый выбор и отдельную позицию инструмента по одинаковым идентификаторам. Считать промах попаданием из-за наличия правильного кандидата где-то в списке нельзя.

## Архив реальных сеток

```console
python -B -m tools.pulse_replay_inputs --sources sources.local.json --manifest windows.local.json
python -B -m tools.replay_pulse_archive windows.local.json replay.local
python -B -m tools.pulse_replay_report windows.local.json replay.local --save delta.local.json
python -B -m tools.review_archive_controls windows.local.json replay.local controls.local --save controls.local.json
python -B -m tools.review_overlapping_guides --replay delta.local.json --manifest windows.local.json --checkpoints replay.local --save overlap.local.json
python -B -m tools.review_replay_disputes --manifest windows.local.json --checkpoints replay.local --save disputes.local.json.gz
python -B -m tools.review_unresolved_quarters windows.local.json quarters.local --save quarters.local.json
python -B -m tools.review_sample_changes windows.local.json changes.local --save changes.local.json
```

Первый шаг связывает абсолютные часы 1 705 участков с локальными оригиналами. Порядок и начало окна, частота, сетка, размер и контрольные суммы участвуют в проверке. Отсутствие карты разрешает проверить только саму таблицу. Число окон включает несколько наблюдений одного места.

При прерывании повторите ту же команду с теми же входами и каталогом. Параметр `--summarize` у обработчиков окон требует завершённых измерений. Смена исходника или алгоритма не разрешает повторно учитывать прежний ответ. Для изменённого алгоритма нужен новый каталог. Несовпадение с сохранённой версией r16 регистрируется даже при намеренном исправлении старой ложной отметки. После такого расхождения проверьте его координаты и отрицательные пробы. Не перезаписывайте исходную таблицу.

Для точного повтора опубликованных измерений сначала выберите версию кода. У снимка `1069a36` находятся исходные журналы 80 и 42 сцен. У `debde8a` сохранено состояние перед повторной проверкой 145 вырезок. Весь набор специализированных проб сравнивайте с `tools/pulse-specialist-v1.json`. В `tests/test_archive_control_replay.py` проверяются исходные часы и каждая из 302 пропущенных общим методом строк. Версия с другой контрольной суммой требует свежего прогона.

## Что запустить перед сведением

```console
python -B -m tools.review_source_pulses request.local.json report.local.json
```

В [исходном запросе](native-pulse-check.md) сохраните реальные сетки `quarter_frames` и `target_quarter_frames` с конечной границей. Если есть независимо измеренные внутренние положения, передайте `subdivision_frames` и `target_subdivision_frames`. Не меняйте размер и не округляйте время через секунды.

1. В парном запросе `coverage_only=true` проверяет исходники и порядок осмотра до выделения дорожек. Рассмотрите очередь полностью. Расхождение в низких частотах и нехватка времени следующей главе имеют разные причины.
2. Для подробной проверки выключите `coverage_only`. Укажите `attack_review=true` на каждом из двух источников. Передавайте выровненные дорожки ударных с подтверждённым происхождением или используйте настроенную локальную модель. Для проверки нарастаний вместе укажите `local_rises=true` и `verify_rises=true`. Для интервалов включите `repeated_spacing=true`.
3. Проверьте основные решения, предложенные другие инструменты, неопределённые ячейки и все позиции между четвертями. Сравните результаты нескольких реальных вырезок. Один и тот же фрагмент с пятью разными ориентирами всё ещё даёт одно окно.
4. Для анализа исполняемого перехода передайте `--review-attacks` команде сборки. Измерения хранятся отдельно, в том числе события за краем клипа. Время предполагаемого инструмента можно использовать для прослушивания. Оно не отменяет проверок основной разметки, переноса и баланса.

## Отдельная проверка деки

```console
python -B -m tools.benchmark_deck_transport --paths pcm.local.json
python -B -m tools.review_deck_transport --source source.wav --deck timed.wav --clock deck.local.json --method combined --preview trial.local.wav
```

`pcm.local.json` связывает хеш подготовленного звука с локальным файлом. Для хеша используется `tools.review_deck_transport.pcm_id`. Это SHA-256 чередующихся левого и правого каналов в little-endian float32 без заголовка. Подмена хешем самого FLAC недопустима.

В `deck.local.json` укажите следующие поля.

| Поле | Смысл |
|---|---|
| `schema` | `interior-clock-v1` |
| `rate` | Единая целая частота дискретизации в Гц |
| `source_pcm`, `deck_pcm` | Хеши декодированного исходного стерео и растянутой деки |
| `source_frames`, `deck_frames` | Парные отсчёты всех внутренних делений в соответствующих файлах, без начальной и конечной границ |
| `groups` | Массив объектов с `index` от нуля и `marks` со знаковыми смещениями подтверждённых контактов относительно позиции источника. Учитывайте сопутствующие атаки |
| `protected` | Индексы неизменяемых позиций, включая прежние подтверждения и ручную разметку |

`translate` переносит группу на подготовленной деке. `native` сохраняет участок исходного стерео. `combined` последовательно рассматривает оба способа. `components` предназначен для поиска расхождения частотных составляющих при уже точной основной фазе. Используйте исходную волну до растяжения. Перед следующим проходом получите новый хеш кандидата и защитите уже принятые точки. Отказ любой запрошенной группы не разрешает запись предпросмотра этой команды. Всю копию переслушайте в контексте соседних глав.

## Что вернулось из готового файла

```console
python -B -m tools.review_master_attacks --source source.wav --deck timed.wav --other other.wav --master master.flac --clock master.local.json
```

Используйте четыре разных файла одной частоты. Источник задаётся в подготовленном стерео. Обе деки задаются ровно на длительность наложения. В мастере читается только объявленная область.

| Поле `master.local.json` | Смысл |
|---|---|
| `schema` | `master-attack-clock-v1` |
| `rate`, `master_start`, `frames` | Частота, первый отсчёт наложения в конкретном файле и длина наложения в отсчётах |
| `source_pcm`, `deck_pcm`, `other_pcm`, `mix_pcm` | Хеши исходника, дек и декодированного участка общей записи |
| `points` | Строки `[id, source_frame, intended_mix_frame]`. Идентификаторы строго возрастают. Координата источника отсчитывается от его начала. Последняя координата отсчитывается от начала наложения и фиксируется до поиска |

Команда выводит диапазон на деке, диапазон в мастере и дополнительное смещение между ними. Код возврата 1 оставляет список проверяемых точек, включая неподтверждённые. Измерение после вычитания оценки соседнего трека полезно для разбора фазы. Оно не устанавливает слышимость инструмента в исходной сумме и не является разрешением на выпуск.

## Две деки в DJ.Studio

```console
python -B -m tools.export_two_decks --template original.djs --manifest pair.local.json --output review.local.djs
```

Нужны рабочий шаблон и объект с `name`, `sources` и `variants`. У источников `a` и `b` задайте разные проверенные `id`, `artist` и `title`. В каждом варианте укажите уникальный `number`, имя `name`, два файла `deck_a` и `deck_b`, фактическое начало наложения на каждой деке, общую сетку `beats_seconds` и метки `marker_seconds_a` и `marker_seconds_b`. Для редактируемого перехода передайте запись `transition` или проверенные `automation` с `automation_source`. Формат примеров проверяется в `tests/test_export_two_decks.py`. Переоткрытие архива и декодирование встроенного звука не подменяют проверку импорта в приложении.

## Проверка атаки под эквалайзером соседней деки

```console
python -m tools.benchmark_master_equalization
python -m tools.benchmark_master_equalization --paths master-inputs.local.json
python -m tools.review_master_attacks --source a.wav --deck warped.wav --other b.wav --master mix.flac --clock clock.local.json --check-eq
```

Первый запуск читает обезличенные доказательства. Второй заново открывает локальные записи по тем же ключам, что и `benchmark_master_readback`. Состав выборки определяется результатами прежней проверки. Любое удаление отказа, замена номера позиции, отсутствие одного из четырёх контрольных прослушиваний без искомой деки или изменение общего диапазона останавливают сверку.

Последняя команда выводит `equalizer_review` рядом с основным измерением. Ключ `--check-eq` не меняет `requires_review` и не разрешает экспорт. Диагностическая команда возвращает ненулевой код при оставшихся расхождениях или отказах. Регрессионный тест проверяет, что они сохранены и объяснены.


## Четыре положения в каждой четверти

В `tools.review_source_pulses` укажите для обеих сторон `attack_review=true` и `phase_probe=true`, а для пары общий `target_quarter_frames`. Обычные результаты сохраняются. Дополнительный раздел `forecast.control_timing` сравнивает исходную и предложенную сетки отдельно для A, B и B − A. В `phases` хранится по две дроби в отсчётах, сначала исходная, затем предложенная. У дроби на первом месте числитель, на втором знаменатель. Отсутствие общей опоры даёт `null`. В `unstable_probes` перечислены сомнительные проверки. Если есть обе пробы, `guarded.omitted` показывает, какие из первоначальных предложений пришлось исключить при совместной проверке. Исходные времена и разметка не заменяются.

```console
python -B -m tools.benchmark_subdivision_previews --plan 28 a
python -B -m tools.preview_subdivisions --clock preflight.local.json --source original.wav --deck solo.wav --aperture --bands
python -B -m tools.benchmark_subdivision_path --plan 28 a
```

Первая команда выдаёт JSON с метками, контрольными суммами двух сигналов, двумя полными сетками и списками защищённых позиций. Сохраните этот вывод в `preflight.local.json` в UTF-8. Для новых данных подготовьте документ той же структуры. Дорожка должна соответствовать указанному состоянию вплоть до каждого отсчёта. В том числе учитываются уже принятые раньше коррекции ярких атак. Вторая команда выполняет пробные изменения в памяти и печатает отдельный отчёт, без экспорта аудио. В нём `full_scale` обозначает отказ от всей дорожки из-за достижения полного цифрового уровня. Третья команда возвращает другой формат, исходную карту сравнения с мастером. Для него используйте `tools.review_subdivision_path` с обеими дорожками и готовым файлом.

У команд `benchmark_subdivision_previews`, `benchmark_subdivision_path` и `benchmark_pair_controls` есть параметр `--detail`. Сводки показывают разные этапы одного перехода. Не складывайте число исправлений, подтверждений и контрольных позиций.

### Проверка перед наложением дорожек

```text
python -B -m tools.benchmark_dry_pairs --detail
python -B -m tools.benchmark_dry_pairs --plan 28
python -B -m tools.review_dry_pair --plan dry.local.json --a source_a.wav warped_a.wav --b source_b.wav warped_b.wav --detail
```

Первая команда сопоставляет сохранённые результаты до и после наложения. Вторая выдаёт карту двух исходников и двух изолированных дорожек для одного перехода. Сохраните её в UTF-8 в `dry.local.json` для третьей команды. Подготовьте четыре файла без изменения частоты дискретизации, уровня, длины или нумерации отсчётов. Для другой пары нужны её собственные контрольные суммы и координаты. Параметр `--detail` при работе со звуком возвращает все пять наблюдений на каждую доступную атаку.

Сводная SHA-256 всех 82 повторных измерений без мастера равна `9618488c5f91580ace361dc18f8c1640cfc86686c6481f8334793e218236f1ae`. Её вычисляет `identity` по списку из номера, `clock_sha256` и `observations_sha256` для каждого перехода по порядку. Архив с подписью нужен для сверки. Команда `review_dry_pair` не читает итоговый микс и не принимает его вместо одной из дорожек.


Добавьте `--check-edges` к `tools.review_dry_pair` или `tools.review_subdivision_path`, чтобы проверить выпадение одного из пяти поисков за границу. Поле `supplementary` содержит независимое заключение и все подтверждения, включая отказы. Сводка без оригиналов доступна через `tools.benchmark_search_boundary --detail`. Предыдущие решения и защитные метки остаются в отчёте.

## Независимая разметка и сравнение фраз

```text
python -B -m tools.review_phrase_response --detail
python -B -m tools.review_phrase_response --sources sources.local.json --ffmpeg ffmpeg --detail
python -B -m tools.prepare_listener_review listener.local --sources sources.local.json --ffmpeg ffmpeg
python -B -m tools.listener_review listener.local --detail
```

Первая команда читает сохранённые измерения, вторая повторяет их с исходниками. Для двух последних команд нужна отдельная рабочая папка. Выберите ещё не существующий адрес в разрешённой рабочей области. Музыкальные вырезки и ответы остаются локально. Передайте каждому участнику одну папку с его копиями WAV и таблицей `marks.csv`. Код возврата 1 последней команды означает, что есть незавершённые случаи. При заполненных формах отдельно проверьте список расхождений между слушателями. Не заполняйте пропуски метками из результатов алгоритма.

### Поиск короткого фронта внутри такта

```text
python -B -m tools.review_short_contacts --detail
python -B -m tools.review_short_contacts --sources sources.local.json --ffmpeg ffmpeg --detail
```

Первая команда проверяет сохранённые результаты по всем восьми дорожкам, вторая повторяет измерения с исходным звуком. Добавьте `--measurements` для получения всех знаковых измерений. Номер четверти начинается с 1, индекс исходной опоры в списке делений начинается с 0. Все интервалы даны в отсчётах при 48 кГц. Отдельно проверяйте конфликты и отказы. Привязка дополнительного фронта не меняет исходный статус ударной.

### Проверка по третьему такту и по трём последовательным атакам

```console
python -B -m tools.review_phase_paths --detail
python -B -m tools.review_fading_repeats --detail
python -B -m tools.review_phase_paths --sources sources.local.json --ffmpeg ffmpeg --detail
python -B -m tools.review_fading_repeats --sources sources.local.json --ffmpeg ffmpeg --detail
```

Первая пара команд повторно оценивает сохранённые измерения, вторая проверяет исходный звук всех восьми записей. Сопоставление `sources.local.json` такое же, как при проверке фраз. В отчёте о тактах номер `quarter` начинается с 1, номера `index` и опор `donors` начинаются с 0. Время начала у `donors` задаётся минимумом и максимумом относительно ориентира проверяемой четверти. В отчёте о затухании `slot` и `target` обозначают индексы шестнадцатых с нуля, а `first`, `middle` и `last` используют абсолютные отсчёты исходного файла. Сопоставляйте обе оценки с разметкой самой атаки.

При разборе новой пары с `attack_review=true` поле `fading_repeats` формируется по первому исходному фрагменту каждой деки. В `checks` хранятся полные показания по тройкам, найденным для всех трёх связей, в том числе не прошедшим дополнительные проверки. Короткий контекст, отсутствие первого или второго повтора и неоднозначность интервала выводятся отдельно. Метки деки и решения приёмки остаются прежними.

## Повторная проверка поправок

```text
python -B -m tools.benchmark_isolated_candidates --detail
python -B -m tools.benchmark_isolated_candidates --plan 26 first
python -B -m tools.benchmark_subdivision_candidates --detail
python -B -m tools.benchmark_subdivision_candidates --plan 26 b --stage dual
python -B -m tools.benchmark_subdivision_candidates --plan 26 b --stage master --attempt first
python -B -m tools.review_dual_contacts --plan dual.local.json --source source.wav --deck deck.wav --preview proposed.wav
python -B -m tools.compare_subdivision_trials --dry --before before.local.json before-report.local.json --after after.local.json after-report.local.json
python -B -m tools.compare_subdivision_trials --before a.json a-report.json b.json b-report.json --after new-a.json new-a-report.json new-b.json new-b-report.json
```

Выберите нужный номер перехода и сохраните выведенный план локально в UTF-8. Для проверки двух атак передайте уже подготовленный вариант звучания отдельным файлом в `--preview`. Для сравнения без мастера нужны планы и подробные отчёты `review_dry_pair --detail`. Для полного сравнения нужны планы и результаты `review_subdivision_path` для каждой стороны. Сравнение при несовпадении источника либо шкалы времени останавливается. При найденном ухудшении оно возвращает код 1 и указывает сторону, позицию и причину. Ранний результат не заменяет проверку после обработки голоса и мастер-канала.

### Проверка небольшого фрагмента с передачей полос

```text
python -B -m tools.review_blend_probe --before before.local.json --after after.local.json --a source_a.wav warped_a.wav revised_a.wav --b source_b.wav warped_b.wav revised_b.wav --require-b 26 --detail
```

Для отдельной проверки с голосами добавьте четыре подготовленных фрагмента в порядке A, B через `--before-voices va.wav vb.wav --after-voices va2.wav vb2.wav`. Проверка чувствительности к средней полосе выполняется отдельно, без голосов, с параметром `--middle-step` от 0 до 8. Сравнивайте ту же сторону и тот же номер позиции, а также разность B − A. Срабатывание в другом месте перехода не подтверждает, что найдена причина отказа.

### Дополнительный поиск в двух направлениях

```console
python -B -m tools.benchmark_reciprocal
python -B -m tools.benchmark_reciprocal_mix
python -B -m tools.review_dry_pair --plan dry.local.json --a source_a.wav warped_a.wav --b source_b.wav warped_b.wav --check-returns
python -B -m tools.review_subdivision_path --source source_a.wav --deck warped_a.wav --other warped_b.wav --master master.flac --clock clock_a.local.json --check-returns
```

Первая команда пересчитывает результаты на 1 972 отдельных измерениях. Вторая требует точного соответствия исходным доказательствам и пересчитывает восемь проверок по мастеру. Две последние команды повторяют измерения на локальном звуке. Формат плана тот же, что у соответствующих команд выше. При включении `--check-returns` сохраняются прежняя оценка и дополнительный раздел `reciprocal`. До проверки итогового звука этот раздел доказывает только сопоставимость с изолированной дорожкой. При проверке мастера список `review` продолжает содержать исходные отказы. Сброс возражения по факту наличия дополнительного раздела запрещён.

### Раннее предупреждение на коротком наложении

```console
python -B -m tools.benchmark_blend_probe --detail
python -B -m tools.benchmark_blend_probe --plan 27 first
```

Первая команда сопоставляет 48 попыток с полным набором предупреждений по стороне и позиции. Вторая выдаёт планы до и после изменения, а также конкретные позиции для проверки. При работе с `tools.review_blend_probe` две пары голосовых дорожек указываются через `--before-voices A.wav B.wav` и `--after-voices revised_A.wav revised_B.wav`. Поддерживаются `--retention 0.68` и отдельный режим `--envelope`, рассчитывающий момент передачи голоса и плавную компенсацию потери уровня. Для изолированного испытания среднего диапазона используйте `--middle-step 0` … `--middle-step 8` без голоса и компенсации уровня.

## Сдвиг записи относительно неподвижной сетки

```powershell
$panel = "tools/pulse-separated-challenge-live-v1.json.gz"
$original = "tools/pulse-contact-interventions-v1.json.gz"
$outer = "tools/pulse-contact-margin-v1.json.gz"
python -B -m tools.review_contact_invariance $panel --replay $original --detail
python -B -m tools.review_contact_margin $panel $original --replay $outer --detail
```

Эта пара отчётов привязана к archive v3, holdout v3, blind v2 и challenge v1. Порядок вмешательств, время и предыдущее решение сверяются при чтении. При изменении детектора сначала получите свежий отчёт с разделением. Для новых измерений вместо параметра `--replay` с именем старого отчёта передайте `--sources sources.local.json --ffmpeg ffmpeg`. Сохраните первый вывод в UTF-8 и передайте его вторым позиционным параметром во вторую команду. Если изменилась подпись алгоритма, старые данные допустимы только для повтора их оценки.

Эксперимент со сдвигами выполняет только заключительную проверку, используя исходный ответ основной разметки. Для оценки самого основного поиска нужен полный проход `--live`. Поле `approved` всегда ложно. Вариант времени для прослушивания не даёт разрешения изменять звук.

## Проверка прежних выпусков

```powershell
python -B -m tools.benchmark_album_history
python -B -m tools.benchmark_album_history --selected --detail
python -B -m tools.benchmark_album_history --masters local-albums.json
```

Первая команда читает числовые отчёты 1 024 наложений. Вторая оставляет заранее выбранные 75 и перечисляет отклонения свыше 3 мс, у которых ранее не было предупреждения той же полосы на той же позиции дорожки или пары. Третья дополнительно проверяет 25 локальных FLAC целиком и все наложения, включая стыки частей. Файл local-albums.json сопоставляет SHA-256 декодированного стерео с местным путём к каждой части. Для контрольной суммы нужен порядок каналов L, R и 24 значащих бита в старших разрядах 32-битных знаковых чисел с младшим байтом первым. Пути и музыка в репозиторий не входят.
