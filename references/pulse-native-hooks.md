# Исходная интеграция проверок в движок

[Обзор результатов](pulse-checkpoint-20261228.md) · [Банки и сравнение версий](pulse-reproduction.md) · [Входы для двух дек](native-pulse-check.md)

## Две конфигурации

В основной ветке сохранены детектор, проверки исходников, прогнозы, сравнение дек и инструменты повторения экспериментов. Действующий рендер и его проверенная синхронизация сохранили свои версии. Поиск изолированного пика и проверка его переноса вынесены в `superdj.pulse_isolated`. Публикация кода проверки сама по себе не включает её во всех режимах сборки.

В исследовательской сборке вызовы были встроены непосредственно в обработку звука. Для работы на той же версии сохранены [описание 215 файлов](pulse-native-hooks.json) и [изменения исходного движка](pulse-native-hooks.patch). Они нужны для измерений на копии и разбора расхождений. Патч не применяется при установке и запуске основной версии.

| Место в исследовательской сборке | Что происходит | Зачем это проверять отдельно |
|---|---|---|
| `analysis.py`, `kick_grid.py`, `percussion.py` | Принимается подтверждённый размер 3 или 4. Сохраняются опоры и результаты измерений | Ошибка в размере меняет группировку всех последующих долей |
| `sync.py`, `pulse_preflight.py` | Изолированные атаки переносятся через карту времени. Перед растяжением оценивается достижимость допуска | Участок может быть непригоден ещё при фиксированной исходящей деке |
| `render.py` до изменения темпа | `before_stretch` и `source_cells` получают исходный сигнал и координаты. При последовательной сборке запускаются `before_incoming` и `pair_forecast` | Нужен замер каждой четверти и её внутренних точек до возможной потери фронта |
| `render.py` после изменения темпа | `observe_deck` сравнивает прочитанный результат с источником. При выполнении условий вызываются `tighten_deck` и `refine_interior` | Измеряем фактический перенос. Сверяем соседние опоры и отсеиваем неподтверждённое смещение |
| `paired_layers.py`, `subdivision_timing.py` | Проверяются несколько фронтов и положение внутри доли. Ручное решение хранится отдельно | Бас и щелчок могут давать разные опоры в одной позиции |
| `render.py` у стыка | `preflight_decks` работает с двумя сигналами до проверки общей волны. В последовательном режиме `before_next_track` оценивает следующий шаг | Взаимное подавление и локальный провал слышны только при проверке фактических сигналов |

Эта сборка воспроизводит исследуемые модули, профиль, два инструмента и 95 файлов тестов. Для остальных файлов взята исходная версия [PR №21](https://github.com/istepachev/AI-Super-DJ/pull/21). Сторонние изменения в подборе репертуара и конфигурации компьютера в экспериментальный патч не входят. PR №21 не требуется сливать с основной веткой.

## Восстановление для исследования

Все команды выполняются из корня репозитория после установки зависимостей проекта. Сначала достаточно выполнить `python -B -m tools.verify_pulse_native`. Это проверяет индекс и содержимое патча без сети. Для полной проверки задайте переменную сеанса `DJ_REPLAY` с именем **новой, ещё не созданной** папки в рабочей области. Инструменты Git должны поддерживать `worktree` и `restore`. Для запуска нужны точные коммиты исходной версии и проверочной базы. Пример для PowerShell допускает локально сохранённый коммит PR №21. Если коммита ещё нет, он запрашивается из того же репозитория.

```powershell
$tree = $env:DJ_REPLAY
if (-not $tree -or (Test-Path -LiteralPath $tree)) { throw 'Choose a new replay directory' }
python -B -m tools.verify_pulse_native
if ($LASTEXITCODE) { throw 'Archive mismatch' }
$index = Get-Content -Raw -Encoding UTF8 -LiteralPath references/pulse-native-hooks.json | ConvertFrom-Json
$patch = (Resolve-Path -LiteralPath "references/$($index.patch)").Path
$engine = $index.engine
$overlay = $index.overlay
$files = @($index.copy)
git cat-file -e "$engine^{commit}" 2>$null
if ($LASTEXITCODE) {
    git fetch --no-tags origin refs/pull/21/head
    if ($LASTEXITCODE) { throw 'Cannot fetch the historical head' }
}
git cat-file -e "$engine^{commit}"
if ($LASTEXITCODE) { throw 'Missing historical engine commit' }
git cat-file -e "$overlay^{commit}"
if ($LASTEXITCODE) { throw 'Missing published detector commit' }
git -c core.autocrlf=false worktree add --detach "$tree" $engine
if ($LASTEXITCODE) { throw 'Cannot create worktree' }
git -c core.autocrlf=false -C "$tree" restore --source=$overlay --worktree -- $files
if ($LASTEXITCODE) { throw 'Failed to restore detector files' }
git -c core.autocrlf=false -C "$tree" apply --check --unidiff-zero --whitespace=nowarn "$patch"
if ($LASTEXITCODE) { throw 'Patch base mismatch' }
git -c core.autocrlf=false -C "$tree" apply --unidiff-zero --whitespace=nowarn "$patch"
if ($LASTEXITCODE) { throw 'Patch failed' }
python -B -m tools.verify_pulse_native --tree "$tree"
if ($LASTEXITCODE) { throw 'Native file mismatch' }
```

Восстановление берёт 201 файл из проверочной базы. Патч затрагивает 58 файлов, включая три добавленных. Эти множества пересекаются. В 45 из 58 файлов сохраняется только исходное число завершающих переводов строк. Параметр `--whitespace=nowarn` сохраняет их. При проверке допускается только перевод CRLF в LF. У каждой записи проверяется SHA-256, файлы Python компилируются без запуска, профиль читается как JSON. Итоговое число проверенных файлов должно быть равно 215. Если контроль не прошёл, работу с этой копией остановить.

## Тесты восстановленной конфигурации

Настройте FFmpeg и Rubber Band по правилам проекта. Сохраните тот же интерпретатор и профиль ресурсов. Продолжайте в той же сессии после проверки файлов.

```powershell
$tests = @($index.files.PSObject.Properties.Name | Where-Object { $_ -like 'tests/*.py' } | Sort-Object)
if ($tests.Count -ne 95) { throw 'Unexpected test selection' }
Push-Location -LiteralPath "$tree"
try {
    python -B -m pytest -q -p no:cacheprovider $tests
    if ($LASTEXITCODE) { throw 'Historical integration test failure' }
} finally {
    Pop-Location
}
```

28 декабря 2026 года после восстановления и проверки всех 215 файлов на Windows прошли 1 027 тестов и 7 вложенных проверок за 862,72 секунды. В отдельной копии повторно проверены восстановление средствами Git и контрольные суммы всех файлов. Проверка исходной интеграции и тесты основной ветки выполняются раздельно. Для переноса вызовов в основной рендер нужно отдельно сравнить источники, деку после переноса, суммарный сигнал, ручные фиксации, восстановление после остановки и повторное чтение мастера. Для каждого изменения времени хранить обе координаты и причину. Ранний прогноз не заменяет окончательную приёмку.
