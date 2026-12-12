# `neat_walking_robot.analysis`

Pliki w `src/neat_walking_robot/analysis/`:

| Moduł | Zawartość |
|---|---|
| `runs.py` | Wczytywanie katalogów przebiegów (`RunData`, `load_run`), wybór i grupowanie przebiegów |
| `structure.py` | Miary struktury genomu: co sieć naprawdę wykorzystuje |
| `replay.py` | Ponowna symulacja najlepszego genomu każdego pokolenia i zapis metryk fizycznych |
| `plots.py` | Wykresy porównujące warianty i tabela podsumowania |

Podpakiet dostarcza dane do pracy dyplomowej. Główny użytkownik to `scripts/plot_runs.py`.

Pojęcia: **przebieg** (run) to jeden trening z jednym ziarnem, zapisany w jednym katalogu
`results/`; **wariant** to zbiór przebiegów o tej samej nazwie (`--name` w `train.py`), różniących
się ziarnem.

## Katalog przebiegu

`scripts/train.py` tworzy katalog `results/<name>_<seed>_<RRRR-MM-DD_GG-MM-SS>/`:

| Plik | Zawartość | Wymagany przez `load_run` |
|---|---|---|
| `<plik>.ini` | Kopia konfiguracji NEAT | tak (przez `training_config.pkl`) |
| `<plik>.yaml` | Kopia konfiguracji treningu | nie |
| `training_config.pkl` | `TrainingConfig` (pickle) | tak |
| `training_config.json` | `TrainingConfig` w czytelnej postaci | nie |
| `run_data.json` | `name`, `generations`, `num_workers`, `pop_size`, `runtime` [s], wersja `neat-python`, `last_commit_hash` (`commit`, `dirty`) | tak |
| `fitness_history.csv` | Na pokolenie: najlepszy i średni fitness | tak |
| `speciation.csv` | Na pokolenie: rozmiary wszystkich gatunków (0 dla gatunków już wymarłych) | tak |
| `species_fitness.csv` | Na pokolenie: fitness gatunków | nie |
| `most_fit_genomes.pkl` | Lista najlepszych genomów kolejnych pokoleń | tak |
| `winner.pkl` | Najlepszy genom całego przebiegu | nie (używa go `replay.py`) |
| `neat-checkpoint-N` | Checkpointy `neat-python` co 10 pokoleń | nie; ignorowane przez git |
| `best_metrics.csv` | Pamięć podręczna `analysis.replay` | nie; tworzy go analiza |

---

## `runs.py`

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
| `load_run(run_dir) -> RunData` | Wczytuje przebieg. `FileNotFoundError`, jeśli brakuje któregoś z `REQUIRED_FILES` (np. przebieg przerwany); `ValueError`, jeśli liczby pokoleń w `fitness_history.csv`, `speciation.csv` i `most_fit_genomes.pkl` się różnią |
| `find_runs(results_dir, patterns) -> list[Path]` | Katalogi pasujące do któregokolwiek wzorca glob, posortowane po nazwie, bez powtórzeń. Wzorzec bez dopasowania to `FileNotFoundError`, żeby literówka nie usunęła po cichu wariantu z wykresu |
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
| `used_inputs` | Wejścia, z których osiągalne jest co najmniej jedno wyjście (z 33) |

`STRUCTURE_FIELDS` to lista nazw tych pól (kolumny tabeli podsumowania).

### Funkcje

| Funkcja | Opis |
|---|---|
| `genome_structure(genome, input_keys, output_keys) -> GenomeStructure` | Miary dla jednego genomu; klucze wejść i wyjść z `genome_config` (w `neat-python` wejścia mają klucze ujemne −1…−33, wyjścia 0…11) |
| `structure_history(run) -> list[GenomeStructure]` | Miary najlepszego genomu każdego pokolenia przebiegu |

---

## `replay.py`

Podczas treningu procesy robocze zwracają tylko fitness, więc dystans, czas trwania i powód końca
epizodu najlepszych genomów nie są zapisywane. Moduł symuluje każdy najlepszy genom jeszcze raz,
bez okna, z konfiguracją `TrainingConfig` danego przebiegu. Kolejne pokolenia często mają ten sam
najlepszy genom (elityzm zachowuje jego klucz), więc każdy klucz genomu jest symulowany raz.

Na maszynie, na której przebieg był trenowany, powtórka jest identyczna co do bitu. Na innej maszynie
(inna kompilacja PyBullet) wyniki mogą się różnić, dlatego każdy rekord zawiera fitness zapisany
i odtworzony.

### `ReplayRecord`

| Pole | Znaczenie |
|---|---|
| `generation` | Numer pokolenia |
| `genome_key` | Klucz najlepszego genomu |
| `saved_fitness` | Fitness z treningu |
| `replayed_fitness` | Fitness z powtórki |
| `max_distance`, `duration`, `toes_path_length` | Jak w `EpisodeMetrics` |
| `end_reason` | Nazwa `EndReason` |
| `mean_duty_factor` | Średni `duty_factor` czterech stóp |
| `touchdowns` | Suma postawień czterech stóp |

### Funkcje

| Funkcja | Opis |
|---|---|
| `create_network(genome, neat_config)` | `FeedForwardNetwork` albo `RecurrentNetwork`, zależnie od `feed_forward` w konfiguracji |
| `simulate_genomes(run, genomes) -> {klucz: (EpisodeMetrics, fitness)}` | Jeden serwer `DIRECT` na wszystkie genomy, rozłączany w `finally`; genomy o powtórzonym kluczu pomijane |
| `replay_best_genomes(run, use_cache=True) -> list[ReplayRecord]` | Rekord na każde pokolenie. Jeśli `best_metrics.csv` istnieje i jego klucze genomów zgadzają się z `run.best_genomes`, zwraca dane z pliku; inaczej symuluje i zapisuje plik |
| `replay_run(run_dir, use_cache=True)` | `replay_best_genomes(load_run(run_dir))`; funkcja najwyższego poziomu, więc może jej użyć pula procesów (jeden przebieg na proces) |
| `fitness_mismatches(records, rel=1e-9) -> int` | Liczba pokoleń, w których odtworzony fitness różni się od zapisanego |

---

## `plots.py`

Wykresy są budowane bezpośrednio na `matplotlib.figure.Figure`, bez `pyplot` i bez backendu GUI,
więc działają w skryptach, procesach roboczych i testach. Etykiety są po polsku.

### Zasady (również dla pracy)

- Fitness różnych funkcji celu ma różne jednostki i skale, więc najlepszy fitness rysuje się
  w osobnych panelach, po jednym na wariant, nigdy na wspólnej osi y (wyjątek:
  `plot_best_fitness_shared`, gdy wszystkie warianty mają tę samą funkcję celu).
- Miary struktury i metryki fizyczne mają wspólne jednostki, więc warianty są na jednym wykresie,
  każdy w stałym kolorze.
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
| `plot_replay(groups, replays) -> Figure` | Dystans i czas epizodu najlepszego genomu na pokolenie; `replays` = `{run.path: list[ReplayRecord]}` |
| `save_figure(fig, base_path, dpi=200) -> list[Path]` | Zapis jako PDF (wektor, do pracy) i PNG |
| `summary_rows(runs, replays=None) -> list[dict]` | Wiersz na przebieg: wartości końcowe przebiegu i ostatniego najlepszego genomu; z `replays` także dystans, czas, powód końca i `fitness_mismatches` |
| `write_summary(rows, path)` | Zapis CSV z kolumnami `SUMMARY_FIELDS` |

Kolumny `summary_all_toes.csv` (`SUMMARY_FIELDS`): `name`, `seed`, `fitness_function`, `generations`,
`runtime_min`, `best_fitness`, `last_improvement`, `mean_fitness_last`, `species_max`,
`species_last`, `best_<pole GenomeStructure>` (7 kolumn), `best_max_distance`, `best_duration`,
`best_end_reason`, `fitness_mismatches` (cztery ostatnie puste bez powtórki).

## Przykład

```python
from multiprocessing import Pool
from pathlib import Path
from neat_walking_robot.analysis import (
    find_runs, group_runs, load_run, plot_best_fitness, plot_replay,
    replay_run, save_figure, summary_rows, write_summary,
)

if __name__ == "__main__":
    dirs = find_runs(Path("results"), ["F0_*", "F1_*", "F2_*"])
    runs = [load_run(d) for d in dirs]
    groups = group_runs(runs)
    with Pool(4) as pool:
        replays = dict(zip(dirs, pool.map(replay_run, dirs)))

    out = Path("figures/przyklad"); out.mkdir(parents=True, exist_ok=True)
    save_figure(plot_best_fitness(groups), out / "best_fitness")
    save_figure(plot_replay(groups, replays), out / "best_replay")
    write_summary(summary_rows(runs, replays), out / "summary_all_toes.csv")
```

## Uwagi

- Wczytanie przebiegu wymaga zgodności klas z `training_config.pkl` i `most_fit_genomes.pkl`
  (patrz uwagi w [training.md](training.md#uwagi)).
- Powtórka używa ziarna przebiegu, więc na terenie nierównym odtwarza ten sam teren co trening.
- `best_metrics.csv` jest unieważniany tylko wtedy, gdy zmieni się lista kluczy najlepszych genomów.
  Po zmianie kodu symulacji (np. funkcji celu, metryk) trzeba go przeliczyć ręcznie:
  `use_cache=False` albo `--no_cache` w `plot_runs.py`.
- `species_count` liczy gatunki żywe w danym pokoleniu, a nie wszystkie, które kiedykolwiek powstały.

Testy: `tests/analysis/test_runs_and_plots.py`, `tests/analysis/test_structure.py`.
