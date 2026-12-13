# Skrypty (`scripts/`)

Wszystkie skrypty uruchamia się z katalogu głównego repozytorium przez `uv run python scripts/<plik>`.
Ścieżki konfiguracji podaje się jako nazwy plików w `configs/train/` i `configs/neat/`, a przebiegi
jako `--series` (podkatalog `results/`) i `--run_name` (katalog przebiegu w serii).

| Skrypt | Rola |
|---|---|
| `train.py` | Jeden przebieg treningu: od zera albo z checkpointu innego przebiegu |
| `replay.py` | Podgląd genomu przebiegu w oknie PyBullet (`GUI`) |
| `validate.py` | Wybór najlepszego genomu przebiegu przez walidację na stałych trasach |
| `plot_runs.py` | Wykresy i tabela podsumowania dla wybranych przebiegów |
| `run_queue.ps1` | Kolejka przebiegów treningu (PowerShell) |

## `train.py`

| Argument | Domyślnie | Znaczenie |
|---|---|---|
| `--train_config` | `train_config.yaml` | Plik w `configs/train/` |
| `--neat_config` | `a1.ini` | Plik w `configs/neat/` |
| `--seed` | `1` | Ziarno przebiegu (NEAT, procesy robocze, teren, cele) |
| `--generations` | `100` | Liczba pokoleń |
| `--pop_size` | z pliku `.ini` | Nadpisanie rozmiaru populacji |
| `--workers` | `0` | Liczba procesów roboczych; ≤ 1: ocena szeregowa w procesie głównym |
| `--name` | `a1_train` | Nazwa wariantu (pierwszy człon nazwy katalogu, grupowanie w analizie) |
| `--series` | wymagane | Podkatalog `results/` dla przebiegu |
| `--restore` | brak | Checkpoint innego przebiegu jako populacja startowa: `<seria>/<przebieg>/neat-checkpoint-<n>` (względem `results/`) |

Przebieg:

1. Sprawdzenie, że checkpoint z `--restore` istnieje (przed utworzeniem katalogu przebiegu).
2. Katalog `results/<series>/<name>_<seed>_<RRRR-MM-DD_GG-MM-SS>/` (istniejący katalog nigdy nie jest
   używany ponownie), kopie `.ini` i `.yaml`, `training_config.pkl` i `.json`.
3. `load_neat_config`; populacja `neat.Population(config, seed=seed)` albo `restore_population`.
4. Reportery: `StdOutReporter`, `StatisticsReporter`, `Checkpointer` (co 10 pokoleń, w katalogu przebiegu).
5. Ocena: `neat.ParallelEvaluator` z `init_worker` (przy `--workers > 1`) albo szeregowo. Przed każdym
   pokoleniem funkcja oceny dostaje ziarno celów `generation_goal_seed(seed, population.generation)`,
   jeśli w YAML włączono `new_goals_every_generation`; w przeciwnym razie ziarno przebiegu.
6. Po treningu: `fitness_history.csv`, `speciation.csv`, `species_fitness.csv`, `most_fit_genomes.pkl`,
   `winner.pkl`, `run_data.json` ([results.md](results.md)).

### `restore_population(checkpoint, neat_config, seed)`

Realizuje program nauczania: nowy przebieg zaczyna od populacji innego przebiegu, ale z własną
konfiguracją (np. większym kątem tras), ziarnem i licznikiem pokoleń od 0.

- Wczytuje populację i zbiór gatunków z checkpointu (gzip + pickle).
- Sprawdza zgodność `num_inputs`, `num_outputs` i `feed_forward` nowej konfiguracji z checkpointem
  (`ValueError`).
- Przenosi `innovation_tracker` i `node_indexer` ze starej konfiguracji: `neat-python` trzyma te
  liczniki w konfiguracji, więc z nową konfiguracją zaczęłyby od nowa i powtarzały numery innowacji
  i klucze neuronów już obecne w genomach.
- Podmienia konfigurację zbioru gatunków (`compatibility_threshold` nowego przebiegu).
- Czyści historię gatunków (`created`, `last_improved`, `fitness`, `adjusted_fitness`,
  `fitness_history`): była mierzona funkcją celu starego przebiegu i decydowałaby o stagnacji
  w nowym.

### `run_data.json`

`series`, `name`, `generations`, `num_workers`, `pop_size`, `runtime` [s], `neat-python_version`,
`last_commit_hash` (`commit`, `dirty`; `None`, jeśli git jest niedostępny), `restored_from`.

## `replay.py`

| Argument | Domyślnie | Znaczenie |
|---|---|---|
| `--series` | wymagane | Seria przebiegu |
| `--run_name` | wymagane | Katalog przebiegu |
| `--delay` | `1` | Spowolnienie odtwarzania (mnożnik czasu rzeczywistego akcji) |
| `--generation` | brak | Najlepszy genom tego pokolenia (`most_fit_genomes.pkl`) zamiast zwycięzcy |

Skrypt odtwarza epizod genomu w oknie `GUI` z konfiguracją przebiegu i ziarnem celów pokolenia
(`episode_goal_seed`). Bez `--generation` odtwarza zwycięzcę i przypisuje mu ostatnie pokolenie,
którego jest najlepszym genomem (`choose_genome`). Po epizodzie drukuje `EpisodeMetrics`, fitness
i liczbę zaliczonych celów.

Opakowania polityki:

- `GoalMarkers`: przy pierwszej akcji osobny `GoalTracker` wylicza pierwsze 30 celów trasy
  (`GOAL_MARKERS`) i rysuje je jako dyski tylko wizualne o promieniu `reach_radius`, z numerami i linią
  trasy. Drugi tracker śledzi robota na tych samych pozach co epizod i przy zaliczeniu maluje cel na
  zielono, a następny na czerwono (oczekujące: pomarańczowe). Widzi zaliczenie o jedną akcję później
  niż epizod.
- `FollowCamera`: kamera trzecioosobowa za korpusem (odległość 1,2 m, pochylenie −20°), z wygładzaniem
  kursu i pozycji (0,1 na akcję). Klawisz **F** w oknie symulacji włącza i wyłącza podążanie;
  wyłączone = zwykła kamera myszą.
- `realtime`: opóźnienie każdej akcji o `k · dt · delay`, żeby ruch odpowiadał czasowi rzeczywistemu.

Dodatkowo ściany są półprzezroczyste, a podłoże dostaje teksturę `checker_blue.png`.

## `validate.py`

| Argument | Domyślnie | Znaczenie |
|---|---|---|
| `--series`, `--run_name` | wymagane | Przebieg |
| `--paths` | `20` | Liczba tras walidacyjnych (do porównań końcowych 40) |
| `--last` | `30` | Walidacja ostatnich N pokoleń |
| `--every` | brak | Dodatkowo co N-te pokolenie od 0 |
| `--generations` | brak | Dokładnie te pokolenia (zastępuje `--last` i `--every`) |
| `--max_turn_angle` | kąt przebiegu | Kąt tras [°], np. sprawdzenie genomu na trudniejszych trasach |
| `--workers` | `1` | Liczba procesów |

Wynik: `results/<series>/<run>/validation_<kąt>deg_<trasy>paths.csv` (rekordy `ValidationRecord`),
na ekranie ranking 10 najlepszych pokoleń, najlepszy kandydat i polecenie `replay.py` z jego
pokoleniem. Opis metody: [analysis.md](neat_walking_robot/analysis.md#validationpy).

## `plot_runs.py`

| Argument | Znaczenie |
|---|---|
| `--series` | Jeden lub więcej podkatalogów `results/` (wymagane) |
| `--runs` | Wzorce glob nazw katalogów przebiegów, np. `"GP_a30_*"` (wymagane) |
| `--out` | Podkatalog `figures/` na wyniki (wymagane) |
| `--replay` | Ponowna symulacja najlepszego genomu każdego pokolenia |
| `--no_cache` | Ignorowanie `best_metrics.csv` |
| `--workers` | Procesy dla `--replay` (jeden przebieg na proces) |

Zapisywane pliki: `best_fitness.pdf/.png`, `best_fitness_shared.pdf/.png` (tylko gdy wszystkie
warianty mają tę samą funkcję celu), `best_structure.pdf/.png`, `summary.csv`, a z `--replay` także
`best_replay.pdf/.png` i kolumny powtórki w `summary.csv`. Nazwy plików są ogólne; po wygenerowaniu
można je zmieniać (np. `best_fitness_single_toe` w serii diagnostycznej).

## `run_queue.ps1`

Uruchamia przebiegi po kolei: lista wariantów `$runs` (nazwa, plik YAML, plik `.ini`), ziarna `$seeds`
(pętla zewnętrzna), wspólna seria `$series`, opcjonalny checkpoint startowy `$restore`, liczba pokoleń
i procesów. Wyjście każdego przebiegu trafia do `logs/<nazwa>_<ziarno>.log` (UTF-16), a błąd jednego
przebiegu nie zatrzymuje kolejki. Komentarz w pliku przypomina o wyłączeniu usypiania komputera
(`powercfg /change standby-timeout-ac 0`) i sprawdzeniu zaplanowanych restartów Windows Update.

## Uwagi

- `replay.py` zawsze buduje `FeedForwardNetwork` (jak `eval_genome`).
- `winner.pkl` to najlepszy genom **ostatniego** pokolenia (zachowanie `neat-python` 2.0.0), a nie
  najlepszy w całym przebiegu. Przy celach zmiennych co pokolenie genom do dalszej pracy wybiera się
  przez `validate.py`.
- `dirty: true` w `run_data.json` pojawia się także wtedy, gdy w repozytorium są tylko nieśledzone
  katalogi przebiegów.

Testy: `tests/scripts/test_train.py`, `tests/scripts/test_replay.py`; `validate.py` w `tests/analysis/test_validation.py`.
