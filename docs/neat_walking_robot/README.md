# Pakiet `neat_walking_robot`: przegląd

Pakiet leży w `src/neat_walking_robot/` (układ `src`, budowany przez `uv_build`, instalowany przez
`uv sync` w trybie edytowalnym). Plik `__init__.py` w korzeniu pakietu jest pusty: wszystko
importuje się z podpakietów, np. `from neat_walking_robot.robot import Robot`. Każdy podpakiet
wystawia swoje publiczne API w `__init__.py` (lista `__all__`).

## Podpakiety

| Podpakiet | Pliki | Odpowiedzialność |
|---|---|---|
| [`simulation`](simulation.md) | `simulation.py` | Parametry świata fizycznego (`SimulationData`) i konfiguracja serwera PyBullet |
| [`environments`](environments.md) | `base.py`, `flat.py`, `rough.py`, `slope.py`, `factory.py` | Ogrodzone areny: podłoże i cztery ściany; fabryka tworząca środowisko z typu i parametrów |
| [`robot`](robot.md) | `robot.py`, `joints.py` | Specyfikacja robota (`RobotSpec`, `A1_ROBOT_SPEC`), klasa `Robot` (ładowanie, tarcie, limity stawów, reset, akcja, obserwacja), inspekcja stawów |
| [`neat_setup`](neat_setup.md) | `setup.py` | Wczytanie pliku `.ini` NEAT z rejestracją własnych funkcji aktywacji (`plain_tanh`) |
| [`training`](training.md) | `config.py`, `goals.py`, `episode.py`, `fitness.py`, `evaluation.py` | Konfiguracja treningu z YAML, zadanie z celem, pętla epizodu i metryki, funkcje celu, ocena genomów w procesach roboczych |
| [`analysis`](analysis.md) | `runs.py`, `structure.py`, `replay.py`, `validation.py`, `plots.py` | Wczytywanie zapisanych przebiegów, miary struktury sieci, ponowna symulacja najlepszych genomów, walidacja na stałych trasach, wykresy i tabela podsumowania |

Rozmiar kodu: ok. 2700 linii (największe moduły: `robot/robot.py` 259, `analysis/plots.py` 257,
`training/episode.py` 254, `analysis/replay.py` 240, `training/config.py` 200).

## Zależności między podpakietami

```mermaid
graph TD
    simulation
    environments
    robot
    neat_setup
    training --> simulation
    training --> environments
    training --> robot
    analysis --> training
    analysis --> neat_setup
    analysis --> simulation
    analysis --> environments
    analysis --> robot
```

Cztery podpakiety bazowe (`simulation`, `environments`, `robot`, `neat_setup`) nie zależą od
siebie nawzajem. `training` składa z nich trening, a `analysis` korzysta z `training`, żeby
odtworzyć przebieg. Zależności zewnętrzne: `pybullet` (pakiet `pybullet-arm64` 3.2.8),
`pybullet_data`, `neat-python`, `numpy`, `pyyaml`, `matplotlib` (tylko `analysis`).

## Przepływ treningu

Trening uruchamia `scripts/train.py` ([scripts.md](../scripts.md)). Pakiet dostarcza wszystkie jego elementy:

```mermaid
flowchart TD
    A["configs/train/*.yaml"] -->|load_training_config| B[TrainingConfig]
    C["configs/neat/*.ini"] -->|load_neat_config| D[neat.Config]
    B --> E["results/&lt;seria&gt;/&lt;name&gt;_&lt;seed&gt;_&lt;data&gt;/<br/>training_config.pkl + .json"]
    D --> F["neat.Population<br/>(od zera albo z checkpointu: --restore)"]
    B -->|init_worker: raz na proces| G["serwer DIRECT + środowisko + Robot"]
    F -->|genom + ziarno celów pokolenia| H[eval_genome]
    G --> H
    H -->|FeedForwardNetwork + make_policy| I[run_episode]
    I -->|EpisodeMetrics| J["FITNESS[funkcja](metrics, params)"]
    J -->|fitness| F
```

1. `load_training_config(yaml, seed)` czyta plik YAML i zwraca niezmienny `TrainingConfig`
   (parametry fizyki, środowiska, robota, epizodu razem z zadaniem z celem i funkcji celu).
2. `train.py` tworzy katalog przebiegu w `results/<seria>/`, kopiuje pliki `.ini` i `.yaml`,
   podmienia `neat_config_path` na kopię `.ini` i zapisuje konfigurację jako `training_config.pkl`
   (do odtworzenia) i `training_config.json` (do czytania).
3. `load_neat_config` wczytuje konfigurację NEAT z funkcją `plain_tanh`. Populacja powstaje od zera
   albo z checkpointu innego przebiegu (`--restore`, program nauczania).
4. `neat.ParallelEvaluator` uruchamia procesy robocze. Każdy z nich raz wywołuje
   `init_worker(training_config)`: tworzy własny serwer PyBullet `DIRECT`, środowisko i robota.
5. Dla każdego genomu `eval_genome` buduje sieć, `run_episode` przeprowadza epizod
   i zwraca `EpisodeMetrics`, a funkcja celu wybrana w YAML zamienia metryki na liczbę (fitness).
   Przy `new_goals_every_generation` każde pokolenie dostaje własne ziarno celów
   (`generation_goal_seed`), wspólne dla wszystkich genomów tego pokolenia.
6. Po treningu `train.py` zapisuje statystyki NEAT, najlepsze genomy wszystkich pokoleń,
   zwycięzcę i `run_data.json` ([results.md](../results.md)).

### Jeden krok sterowania

```
obserwacja robota (30) + wektor do celu (2)  --net.activate-->  12 wyjść w [-1, 1]
      ^                                                                |
      |                                                  scale_to_velocity: × 21 rad/s
      |                                                                |
      +-----  k × p.stepSimulation()  <---  VELOCITY_CONTROL, moment ≤ 33,5 N·m
```

Przy obecnych konfiguracjach `dt = 1/480 s` i `k = 8`, więc sieć działa z częstotliwością
60 Hz, a 30-sekundowy epizod ma 1800 kroków sterowania (14 400 kroków fizyki).

## Przepływ analizy

`scripts/plot_runs.py` wybiera katalogi przebiegów w seriach wzorcami glob (`find_runs`), wczytuje je
(`load_run`), grupuje po nazwie wariantu (`group_runs`), opcjonalnie symuluje ponownie najlepszy
genom każdego pokolenia (`replay_run`) i rysuje wykresy (`plot_*`, `save_figure`) oraz tabelę
`summary.csv` (`summary_rows`, `write_summary`). `scripts/validate.py` wybiera najlepszy genom przebiegu
z zadaniem z celem przez walidację na stałym zestawie tras (`validate_genomes`). Szczegóły w
[analysis.md](analysis.md).

## Konwencje w kodzie

- **Parametry jako niezmienne dataclassy.** `SimulationData`, `BaseEnvironmentData` (i pochodne),
  `RobotSpec`, `GoalParams`, `EpisodeParams`, `FitnessParams`, `EpisodeMetrics`, `TrainingConfig` są
  `@dataclass(frozen=True, kw_only=True)`. Walidacja wartości odbywa się w `__post_init__`
  (`ValueError` z opisem). Niezmienność pozwala bezpiecznie przekazywać konfigurację do procesów
  roboczych, a picklowanie jest potrzebne do `training_config.pkl` i `ParallelEvaluator`.
  Zmiana wartości: `dataclasses.replace(obj, pole=...)`.
- **Jawny `physicsClientId`.** Każde wywołanie PyBullet, które dotyczy serwera, dostaje
  `physicsClientId`. Dzięki temu w jednym procesie może działać kilka serwerów (np. testy, analiza)
  i nic nie trafia przypadkiem do domyślnego serwera.
- **Jeden serwer na proces, reset zamiast przeładowania.** Środowisko i robot powstają raz
  w `init_worker`; każdy epizod zaczyna się od `Robot.reset()`, który przywraca stan początkowy
  bez ponownego wczytywania URDF.
- **Determinizm.** `prepare_simulation` włącza `deterministicOverlappingPairs`. Ziarno przebiegu
  (`seed`) trafia do generatora terenu (`RoughEnvironment`), do `neat.Population`, do `ParallelEvaluator`
  i do generatora celów (`GoalTracker`). Na tej samej maszynie powtórna symulacja genomu daje ten sam
  fitness; `analysis.replay` to sprawdza (`fitness_mismatches`).
- **Rejestry zamiast warunków.** Typy środowisk (`environments.factory._REGISTRY`), funkcje celu
  (`training.fitness.FITNESS`), specyfikacje robotów (`training.config.ROBOT_SPECS`) i funkcje
  aktywacji (`neat_setup.setup._ACTIVATION_FUNCTIONS_REGISTRY`) są słownikami. Nowy wariant
  dodaje się jednym wpisem; plik YAML wybiera go po nazwie.
- **Język.** Kod, identyfikatory, komentarze i docstringi po angielsku; etykiety wykresów po polsku
  (pod pracę dyplomową).

## Publiczne API w skrócie

| Import | Najważniejsze nazwy |
|---|---|
| `neat_walking_robot.simulation` | `SimulationData`, `prepare_simulation`, `connect_and_configure_simulation` |
| `neat_walking_robot.environments` | `BaseEnvironment`, `BaseEnvironmentData`, `FlatEnvironment`, `RoughEnvironment`, `RoughEnvironmentData`, `SlopeEnvironment`, `SlopeEnvironmentData`, `EnvironmentType`, `create_environment`, `get_environment_data_type` |
| `neat_walking_robot.robot` | `RobotSpec`, `A1_ROBOT_SPEC`, `Robot`, `JointInfo`, `JointType`, `ShapeType`, `get_joint_info`, `get_joints_info`, `joint_table`, `total_mass` |
| `neat_walking_robot.neat_setup` | `load_neat_config` |
| `neat_walking_robot.training` | `TrainingConfig`, `load_training_config`, `load_run_config`, `save_training_config_to_json`, `save_training_config_to_pickle`, `to_json`, `GoalParams`, `GoalTracker`, `NoGoal`, `create_goal_tracker`, `generation_goal_seed`, `EpisodeParams`, `EpisodeMetrics`, `EndReason`, `run_episode`, `FitnessParams`, `FitnessFunction`, `FITNESS`, `init_worker`, `eval_genome`, `eval_genomes`, `make_policy` |
| `neat_walking_robot.analysis` | `RunData`, `load_run`, `find_runs`, `group_runs`, `last_improvement`, `GenomeStructure`, `genome_structure`, `structure_history`, `ReplayRecord`, `replay_best_genomes`, `replay_run`, `episode_goal_seed`, `height_score`, `fitness_mismatches`, `ValidationRecord`, `validate_genomes`, `validation_seeds`, `best_candidate`, `write_validation`, `plot_best_fitness`, `plot_best_fitness_shared`, `plot_structure`, `plot_replay`, `save_figure`, `summary_rows`, `write_summary` |

## Testy

Testy pakietu leżą w `tests/`, w podkatalogach o nazwach podpakietów (`tests/simulation`,
`tests/environments`, `tests/robot`, `tests/training`, `tests/analysis`) oraz `tests/scripts`
dla skryptów. Uruchomienie: `uv run pytest`. Opis zakresu: [tests.md](../tests.md).
