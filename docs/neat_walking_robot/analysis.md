# `neat_walking_robot.analysis`

Pliki w `src/neat_walking_robot/analysis/`:

| Moduł | Zawartość |
|---|---|
| `runs.py` | Wczytywanie katalogów przebiegów (`RunData`, `load_run`), wybór i grupowanie przebiegów |
| `structure.py` | Miary struktury genomu: co sieć naprawdę wykorzystuje |
| `replay.py` | Ponowna symulacja najlepszego genomu każdego pokolenia i zapis metryk fizycznych |
| `validation.py` | Walidacja najlepszych genomów na stałym zestawie tras zadania z celem |
| `plots.py` | Wykresy porównujące warianty i tabela podsumowania |

Podpakiet dostarcza dane do pracy dyplomowej. Główni użytkownicy to `scripts/plot_runs.py`
i `scripts/validate.py` ([scripts.md](../scripts.md)).

Pojęcia: **przebieg** (run) to jeden trening z jednym ziarnem, zapisany w jednym katalogu;
**wariant** to zbiór przebiegów o tej samej nazwie (`--name` w `train.py`), różniących się ziarnem;
**seria** to podkatalog `results/<seria>/` grupujący przebiegi jednego eksperymentu
([results.md](../results.md)).

---

## `runs.py`

Pliki wymagane w katalogu przebiegu (`REQUIRED_FILES`): `run_data.json`, `training_config.pkl`,
`fitness_history.csv`, `speciation.csv`, `most_fit_genomes.pkl` oraz kopia `.ini` wskazana przez
`training_config.pkl`.

### `RunData`

`@dataclass(frozen=True)`

| Pole | Znaczenie |
|---|---|
| `path` | Katalog przebiegu |
| `name` | Nazwa wariantu (z `run_data.json`) |
| `seed` | Ziarno (z `TrainingConfig`) |
| `training_config` | `TrainingConfig` |
| `neat_config` | `neat.Config` wczytany przez `load_neat_config` z kopii `.ini` |
| `best_fitness` | Najlepszy fitness każdego pokolenia |
| `mean_fitness` | Średni fitness populacji w każdym pokoleniu |
| `species_count` | Liczba żywych gatunków (rozmiar > 0) w każdym pokoleniu |
| `best_genomes` | Najlepszy genom każdego pokolenia |
| `runtime` | Czas treningu [s] |

Właściwości: `generations` (liczba pokoleń = `len(best_fitness)`), `label` (`"<name> (seed <seed>)"`).

### Funkcje

| Funkcja | Opis |
|---|---|
| `load_run(run_dir) -> RunData` | Wczytuje przebieg. `FileNotFoundError`, jeśli brakuje któregoś z wymaganych plików (np. przebieg przerwany); `ValueError`, jeśli liczby pokoleń w `fitness_history.csv`, `speciation.csv` i `most_fit_genomes.pkl` się różnią |
| `find_runs(series_dirs, patterns) -> list[Path]` | Katalogi przebiegów w podanych katalogach serii, pasujące do któregokolwiek wzorca glob, posortowane po nazwie, bez powtórzeń. Wzorzec bez dopasowania we wszystkich seriach albo nieistniejący katalog serii to `FileNotFoundError`, żeby literówka nie usunęła po cichu wariantu z wykresu. Przebiegi różnych serii o tej samej nazwie trafiają do jednej grupy |
| `group_runs(runs) -> dict[str, list[RunData]]` | Grupowanie po `name`; grupy i ziarna posortowane |
| `last_improvement(best_fitness) -> int` | Pokolenie ostatniego wzrostu najlepszego fitnessu (0, jeśli nie rósł) |
| `read_csv_rows(path)` | Wiersze CSV bez pustych; `StatisticsReporter` na Windows zapisuje pusty wiersz po każdym wierszu |

---

## `structure.py`

Genom `neat-python` zawiera połączenia wyłączone i neurony, które nie leżą na żadnej ścieżce od
wejścia do wyjścia. Liczba genów zawyża więc rozmiar sieci. Moduł analizuje graf **włączonych**
połączeń:

- węzły osiągalne z wejść: przejście w przód od wejść,
- węzły prowadzące do wyjść: przejście wstecz od wyjść,
- połączenie lub neuron jest **efektywny**, gdy leży na jakiejś ścieżce wejście → wyjście.

Wyjście nieosiągalne z żadnego wejścia ma stałą wartość (aktywacja biasu albo stałych z neuronów bez
wejść). Przy `VELOCITY_CONTROL` stała wartość oznacza stałą prędkość stawu, więc staw dojeżdża do
limitu i tam zostaje.

### `GenomeStructure`

| Pole | Znaczenie |
|---|---|
| `hidden_nodes` | Wszystkie geny węzłów, które nie są wyjściami (wejścia nie mają genów węzłów) |
| `connections` | Wszystkie geny połączeń, włączone i wyłączone |
| `enabled_connections` | Włączone połączenia |
| `effective_hidden_nodes` | Neurony ukryte na ścieżce wejście → wyjście |
| `effective_connections` | Włączone połączenia na ścieżce wejście → wyjście |
| `connected_outputs` | Wyjścia osiągalne z co najmniej jednego wejścia (z 12) |
| `used_inputs` | Wejścia, z których osiągalne jest co najmniej jedno wyjście (z 32) |

`STRUCTURE_FIELDS` to lista nazw tych pól (kolumny tabeli podsumowania).

### Funkcje

| Funkcja | Opis |
|---|---|
| `genome_structure(genome, input_keys, output_keys) -> GenomeStructure` | Miary dla jednego genomu; klucze wejść i wyjść z `genome_config` (w `neat-python` wejścia mają klucze ujemne −1…−32, wyjścia 0…11) |
| `structure_history(run) -> list[GenomeStructure]` | Miary najlepszego genomu każdego pokolenia przebiegu |

---

## `replay.py`

Podczas treningu procesy robocze zwracają tylko fitness, więc metryki fizyczne najlepszych genomów nie
są zapisywane. Moduł symuluje każdy najlepszy genom jeszcze raz, bez okna, z konfiguracją
`TrainingConfig` danego przebiegu i z ziarnem celów jego pokolenia.

Na maszynie, na której przebieg był trenowany, powtórka jest identyczna co do bitu. Na innej maszynie
(inna kompilacja PyBullet) wyniki mogą się różnić, dlatego każdy rekord zawiera fitness zapisany
i odtworzony.

### `ReplayRecord`

| Pole | Znaczenie |
|---|---|
| `generation`, `genome_key` | Numer pokolenia i klucz najlepszego genomu |
| `saved_fitness`, `replayed_fitness` | Fitness z treningu i z powtórki |
| `max_distance`, `duration`, `end_reason` | Jak w `EpisodeMetrics` (`end_reason` jako nazwa) |
| `toes_path_length` | Suma dróg czterech stóp [m] |
| `fr_toe_path`, `fl_toe_path`, `rr_toe_path`, `rl_toe_path` | Droga każdej stopy [m] |
| `mean_duty_factor`, `touchdowns` | Średni współczynnik podparcia i suma postawień czterech stóp |
| `fr_touchdowns` … `rl_touchdowns` | Postawienia każdej stopy |
| `fr_duty_factor` … `rl_duty_factor` | Współczynnik podparcia każdej stopy |
| `mean_height` | Średnia wysokość korpusu po wykonanych krokach [m] |
| `body_contact_share` | Udział wykonanych kroków z kontaktem korpusu |
| `height_score` | H z `distance_x_height` (średni współczynnik postawy na zaplanowane kroki), z progami wysokości przebiegu |
| `goals_reached`, `mean_goal_progress` | Zaliczone cele i średni postęp do celu po wykonanych krokach [m/s] (0 bez zadania z celem) |

`RECORD_FIELDS` to lista nazw pól (kolumny `best_metrics.csv`).

### Funkcje

| Funkcja | Opis |
|---|---|
| `create_network(genome, neat_config)` | `FeedForwardNetwork` albo `RecurrentNetwork`, zależnie od `feed_forward` w konfiguracji |
| `episode_goal_seed(config, generation) -> int` | Ziarno celów, z którym trenowało dane pokolenie: `generation_goal_seed(seed, generation)` przy `new_goals_every_generation`, w przeciwnym razie ziarno przebiegu (także dla przebiegów zapisanych przed 2026-12-12, które nie mają tego pola) |
| `simulate_episodes(run, jobs) -> {(klucz genomu, ziarno): (EpisodeMetrics, fitness)}` | Epizody dla par (genom, ziarno celów) na jednym serwerze `DIRECT` (rozłączanym w `finally`); para powtórzona jest symulowana raz |
| `simulate_genomes(run, genomes) -> {klucz: (EpisodeMetrics, fitness)}` | `simulate_episodes` z ziarnem przebiegu dla każdego genomu |
| `height_score(metrics, fitness_params) -> float` | H według wzoru z `distance_x_height` |
| `replay_best_genomes(run, use_cache=True) -> list[ReplayRecord]` | Rekord na każde pokolenie. Jeśli `best_metrics.csv` istnieje, ma bieżące kolumny i jego klucze genomów zgadzają się z `run.best_genomes`, zwraca dane z pliku; inaczej symuluje i zapisuje plik. Przy stałym ziarnie celów genom powtórzony przez elityzm jest symulowany raz, przy celach zmiennych co pokolenie każde pokolenie dostaje własny epizod |
| `replay_run(run_dir, use_cache=True)` | `replay_best_genomes(load_run(run_dir))`; funkcja najwyższego poziomu, więc może jej użyć pula procesów (jeden przebieg na proces) |
| `fitness_mismatches(records, rel=1e-9) -> int` | Liczba pokoleń, w których odtworzony fitness różni się od zapisanego |

---

## `validation.py`

Przy `new_goals_every_generation` każde pokolenie trenuje na własnej trasie, więc najlepszy genom
pokolenia jest najlepszy tylko na tej jednej trasie (często łatwej), a zwycięzca (najlepszy genom
ostatniego pokolenia) nie musi być najlepszym chodzącym genomem przebiegu. Moduł symuluje najlepsze
genomy wybranych pokoleń na tych samych `paths` trasach, których nie widziało żadne pokolenie treningu,
i porównuje je średnim fitnessem.

Trasy mają ziarna `VALIDATION_SEED_BASE + k` = 10⁹ + k (k = 0, 1, …), daleko od ziaren treningowych
(ziarno · 100 000 + pokolenie), więc są takie same dla każdego przebiegu i genomu.

### `ValidationRecord`

| Pole | Znaczenie |
|---|---|
| `generation`, `genome_key` | Pokolenie i klucz jego najlepszego genomu |
| `saved_fitness` | Fitness z treningu (na trasie tego pokolenia) |
| `mean_fitness`, `min_fitness` | Średni i najmniejszy fitness na trasach walidacyjnych |
| `mean_goals` | Średnia liczba zaliczonych celów na trasę |
| `early_ends` | Liczba tras zakończonych przed limitem czasu (upadek, kontakt korpusu, ściana) |
| `mean_height` | Średnia z tras średniej wysokości korpusu [m] |
| `body_contact_share` | Średnia z tras udziału kroków z kontaktem korpusu |
| `paths` | Liczba tras |

`VALIDATION_FIELDS` to lista nazw pól (kolumny pliku CSV).

### Funkcje

| Funkcja | Opis |
|---|---|
| `validation_seeds(paths) -> list[int]` | Ziarna tras walidacyjnych; `paths ≥ 1` |
| `with_turn_angle(run, max_turn_angle)` | Kopia `RunData` z innym kątem tras [rad] (do sprawdzenia genomu na trasach łatwiejszych lub trudniejszych niż treningowe); `None` zostawia kąt przebiegu; przebieg bez zadania z celem: `ValueError` |
| `validate_genomes(run, generations, paths=10, max_turn_angle=None, workers=1) -> list[ValidationRecord]` | Rekord na każde pokolenie (w podanej kolejności). Genom powtórzony przez elityzm jest symulowany raz na trasę. Przy `workers > 1` epizody dzielone są między procesy, każdy z własnym serwerem `DIRECT`. Pokolenie spoza przebiegu: `ValueError` |
| `best_candidate(records) -> ValidationRecord` | Rekord o najwyższym średnim fitnessie (przy remisie wcześniejsze pokolenie) |
| `write_validation(path, records)` | Zapis CSV z kolumnami `VALIDATION_FIELDS` |

---

## `plots.py`

Wykresy są budowane bezpośrednio na `matplotlib.figure.Figure`, bez `pyplot` i bez backendu GUI,
więc działają w skryptach, procesach roboczych i testach. Etykiety są po polsku.

### Zasady (również dla pracy)

- Fitness różnych funkcji celu ma różne jednostki i skale, więc najlepszy fitness rysuje się
  w osobnych panelach, po jednym na wariant, nigdy na wspólnej osi y (wyjątek:
  `plot_best_fitness_shared`, gdy wszystkie warianty mają tę samą funkcję celu).
- Miary struktury i metryki fizyczne mają wspólne jednostki, więc warianty są na jednym wykresie,
  każdy w stałym kolorze (paleta `COLORS`, stała kolejność).
- Każde ziarno to cienka, jasna linia; mediana ziaren to linia gruba. Linie schodkowe, bo najlepszy
  genom zmienia się skokowo.
- Przebiegi o różnej liczbie pokoleń są przycinane do najkrótszego.
- Jedna figura mieści najwyżej 8 wariantów (rozmiar palety `COLORS`); więcej daje `ValueError`.

### Funkcje

| Funkcja | Wykres |
|---|---|
| `plot_best_fitness(groups, show_mean=True) -> Figure` | Najlepszy (i opcjonalnie średni, linia przerywana) fitness na pokolenie; jeden panel na wariant, do 3 kolumn |
| `plot_best_fitness_shared(groups) -> Figure` | Mediany najlepszego i średniego fitnessu wszystkich wariantów na wspólnych osiach; `ValueError`, jeśli warianty mają różne funkcje celu |
| `plot_structure(groups) -> Figure` | Struktura najlepszego genomu na pokolenie: neurony ukryte, włączone połączenia, połączenia efektywne, wyjścia osiągalne z wejść |
| `plot_replay(groups, replays) -> Figure` | Dystans, czas epizodu i średnia wysokość korpusu najlepszego genomu na pokolenie, w jednym wierszu; `replays` = `{run.path: list[ReplayRecord]}` |
| `save_figure(fig, base_path, dpi=200) -> list[Path]` | Zapis jako PDF (wektor, do pracy) i PNG |
| `summary_rows(runs, replays=None) -> list[dict]` | Wiersz na przebieg: wartości końcowe przebiegu i ostatniego najlepszego genomu; z `replays` także metryki powtórki i `fitness_mismatches` |
| `write_summary(rows, path)` | Zapis CSV z kolumnami `SUMMARY_FIELDS` |

Kolumny `summary.csv` (`SUMMARY_FIELDS`): `name`, `seed`, `fitness_function`, `generations`,
`runtime_min`, `best_fitness`, `last_improvement`, `mean_fitness_last`, `species_max`,
`species_last`, `best_<pole GenomeStructure>` (7 kolumn), `best_max_distance`, `best_duration`,
`best_end_reason`, `best_mean_height`, `best_body_contact_share`, `best_height_score`,
`best_goals_reached`, `best_mean_goal_progress`, `fitness_mismatches` (kolumny powtórki puste bez
`replays`).

## Przykład

```python
from multiprocessing import Pool
from pathlib import Path
from neat_walking_robot.analysis import (
    best_candidate, find_runs, group_runs, load_run, plot_best_fitness, plot_replay,
    replay_run, save_figure, summary_rows, validate_genomes, write_summary,
)

if __name__ == "__main__":
    dirs = find_runs([Path("results/flat_stage_1_2026-12-12")], ["GP_a30_*"])
    runs = [load_run(d) for d in dirs]
    groups = group_runs(runs)
    with Pool(4) as pool:
        replays = dict(zip(dirs, pool.map(replay_run, dirs)))

    out = Path("figures/przyklad"); out.mkdir(parents=True, exist_ok=True)
    save_figure(plot_best_fitness(groups), out / "best_fitness")
    save_figure(plot_replay(groups, replays), out / "best_replay")
    write_summary(summary_rows(runs, replays), out / "summary.csv")

    records = validate_genomes(runs[0], list(range(270, 300)), paths=20, workers=8)
    print(best_candidate(records))
```

## Uwagi

- Wczytanie przebiegu wymaga zgodności klas z `training_config.pkl` i `most_fit_genomes.pkl`
  (patrz uwagi w [training.md](training.md#uwagi)). Przebiegi sprzed 2026-12-10 (33 wejścia) są na
  gałęzi archiwalnej i z bieżącym kodem się nie wczytają.
- Powtórka używa ziarna przebiegu do terenu i ziarna celów pokolenia do zadania z celem, więc
  odtwarza warunki treningu.
- `best_metrics.csv` jest unieważniany, gdy zmieni się lista kluczy najlepszych genomów albo zestaw
  kolumn (`RECORD_FIELDS`). Po zmianie kodu symulacji (np. funkcji celu, metryk) bez zmiany kolumn
  trzeba go przeliczyć ręcznie: `use_cache=False` albo `--no_cache` w `plot_runs.py`.
- Wykres `best_replay` przebiegu z celami zmiennymi co pokolenie jest zaszumiony: każdy punkt to inna
  trasa. Do porównań wariantów służy walidacja na stałych trasach.
- `species_count` liczy gatunki żywe w danym pokoleniu, a nie wszystkie, które kiedykolwiek powstały.

Testy: `tests/analysis/test_runs_and_plots.py`, `tests/analysis/test_structure.py`,
`tests/analysis/test_validation.py`.
