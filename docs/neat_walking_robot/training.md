# `neat_walking_robot.training`

Pliki w `src/neat_walking_robot/training/`:

| Moduł | Zawartość |
|---|---|
| `config.py` | `TrainingConfig`, wczytywanie konfiguracji z YAML, zapis i odczyt konfiguracji przebiegu |
| `episode.py` | `EpisodeParams`, `EpisodeMetrics`, `EndReason`, pętla epizodu `run_episode` |
| `fitness.py` | `FitnessParams`, funkcje celu, `FitnessFunction`, rejestr `FITNESS` |
| `evaluation.py` | Ocena genomów: `init_worker`, `eval_genome`, `eval_genomes`, `make_policy` |

Zależności wewnątrz podpakietu: `fitness` → `episode`; `config` → `episode`, `fitness`;
`evaluation` → `config`, `episode`, `fitness`.

---

## `config.py`: konfiguracja treningu

### `TrainingConfig`

`@dataclass(frozen=True, kw_only=True)`. Komplet ustawień jednego przebiegu poza konfiguracją NEAT.

| Pole | Typ | Źródło |
|---|---|---|
| `simulation_data` | `SimulationData` | sekcja `simulation` |
| `env_type` | `EnvironmentType` | `environment.type` |
| `env_data` | `BaseEnvironmentData` lub pochodna | pozostałe klucze sekcji `environment` |
| `robot_spec` | `RobotSpec` | `robot.spec` + `robot.overrides` |
| `episode_params` | `EpisodeParams` | sekcja `episode` |
| `fitness_params` | `FitnessParams` | `fitness.params` |
| `fitness_function` | `FitnessFunction` | `fitness.function` |
| `neat_config_path` | `Path` | ustawia `train.py` (patrz niżej) |
| `seed` | `int` | argument `--seed` skryptu |

### Format pliku YAML

Plik ma dokładnie pięć sekcji: `simulation`, `environment`, `robot`, `episode`, `fitness`. Brak
sekcji albo nieznana sekcja kończy się `ValueError`.

```yaml
simulation:
  physics_frequency: 480          # Hz; dt = 1 / physics_frequency
  gravity: [0.0, 0.0, -9.81]
  num_solver_iterations: 50

environment:
  type: flat_environment          # flat_environment | rough_environment | slope_environment
  track_length: 200
  track_width: 200
  wall_height: 3.0
  wall_thickness: 0.25
  ground_thickness: 0.2
  friction: 1.0
  lowest_ground_point: -0.2
  start_pos: [0.0, 0.0]
  buffer_space: 0.5

robot:
  spec: a1                        # klucz w ROBOT_SPECS
  overrides: {}                   # np. {toes_friction: 1.0, max_joint_effort: 20.0}

episode:
  episode_time: 30                # s
  k: 8                            # kroki fizyki na jedną akcję
  end_on_body_contact: true       # opcjonalne, domyślnie true

fitness:
  function: distance_x_survival   # wartość z FitnessFunction
  params: {time_weight: 0.05}
```

Zasady sprawdzania:

| Sekcja | Klucze dozwolone | Klucze wymagane | Uwagi |
|---|---|---|---|
| `simulation` | `physics_frequency`, `gravity`, `num_solver_iterations` | wszystkie trzy (brak daje `KeyError`) | |
| `environment` | `type` i pola klasy parametrów **dowolnego** typu środowiska | `type` i pola bez wartości domyślnej w klasie parametrów wybranego typu | klucze innego typu są ignorowane (np. pola terenu w pliku płaskiej areny); klucz nienależący do żadnego typu to błąd; listy są zamieniane na krotki |
| `robot` | `spec`, `overrides` | `spec` | `overrides` przez `dataclasses.replace`; nieznane pole daje `TypeError` |
| `episode` | `episode_time`, `k`, `end_on_body_contact` | `episode_time`, `k` | `end_on_body_contact` musi być wartością logiczną YAML (`true`/`false`); napis `"false"` jest odrzucany |
| `fitness` | `function`, `params` | oba (brak daje `KeyError`) | `params` musi zawierać `time_weight`, także dla funkcji, które go nie używają |

### Funkcje

| Funkcja | Opis |
|---|---|
| `load_training_config(path, seed) -> TrainingConfig` | Czyta YAML (`yaml.safe_load`, UTF-8), sprawdza klucze, buduje dataclassy; walidację wartości robią `__post_init__` poszczególnych klas |
| `save_training_config_to_pickle(training_config, path)` | Zapisuje `path/training_config.pkl` (do odtworzenia przebiegu) |
| `save_training_config_to_json(training_config, path)` | Zapisuje `path/training_config.json` (do czytania; enumy jako nazwy, ścieżki jako tekst) |
| `to_json(o)` | Hak `default` dla `json.dump`: `Enum` → nazwa, reszta → `str` |
| `load_pickle(path)` | Wczytuje dowolny plik pickle |
| `load_run_config(run_dir) -> (TrainingConfig, winner, Path)` | Konfiguracja, zwycięzca (`winner.pkl`) i ścieżka do kopii `.ini` w katalogu przebiegu; używa go `scripts/replay.py` |
| `calculate_stride_params(height, velocity, gravity) -> (czas kroku, długość kroku)` | Wzór Alexandra na długość kroku z liczby Froude'a: λ = 2,3 · h · (v² / (g·h))^0,3, czas = λ / v. Pomocnicza przy doborze `episode_time` i rozmiaru areny; kod pakietu jej nie wywołuje |

Stałe modułu: `PROJECT_ROOT` (katalog główny repozytorium, trzy poziomy nad `src/neat_walking_robot/training/`),
`ROBOT_SPECS = {"a1": A1_ROBOT_SPEC}`, `SECTIONS` (nazwy pięciu sekcji).

### `neat_config_path`

`load_training_config` wpisuje tam tymczasowo `PROJECT_ROOT`, bo plik YAML nie wskazuje pliku NEAT.
`train.py` kopiuje `.ini` do katalogu przebiegu i podmienia pole (`dataclasses.replace`) na ścieżkę
kopii, zanim zapisze konfigurację. Przy odczycie (`load_run_config`, `analysis.load_run`) liczy się
tylko **nazwa** pliku z tej ścieżki; plik jest szukany w katalogu przebiegu, więc przebieg można
przenieść na inny komputer.

---

## `episode.py`: epizod i metryki

### `EpisodeParams`

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `episode_time` | wymagane | Nominalna długość epizodu [s], > 0 |
| `k` | wymagane | Liczba kroków fizyki na jedną akcję sieci, > 0 |
| `end_on_body_contact` | `True` | Czy kontakt podłoża z inną częścią robota niż stopa kończy epizod |

Liczba kroków sterowania: `round(episode_time / (k · dt))`; częstotliwość sterowania: 1 / (k · dt).

### `EndReason`

| Wartość | Kiedy |
|---|---|
| `WALL` | robot dotknął którejś ze ścian |
| `BODY_CONTACT` | podłoże dotknęło ogniwa, które nie jest stopą (korpus, biodro, udo, łydka); tylko przy `end_on_body_contact` |
| `FALL` | \|roll\| lub \|pitch\| korpusu > `robot.fall_threshold` |
| `TIME_LIMIT` | minął cały `episode_time` |
| `GOAL` | zdefiniowane, obecnie nieużywane |

### `EpisodeMetrics`

| Pole | Znaczenie |
|---|---|
| `max_distance` | Największa odległość pozioma (x, y) korpusu od pozycji startowej w trakcie epizodu [m]; maksimum, nie odległość końcowa |
| `toes_path_length` | Suma długości dróg czterech stóp, próbkowanych po każdym kroku sterowania [m] |
| `duty_factor` | `{stopa: ułamek próbek z kontaktem}` (0–1) |
| `touchdowns` | `{stopa: liczba postawień stopy}` (z filtrem, patrz niżej) |
| `end_reason` | `EndReason` |
| `episode_length` | Nominalna długość epizodu (`episode_time`) [s] |
| `duration` | Rzeczywisty czas trwania epizodu [s]; wielokrotność `k · dt` |

### `run_episode(robot, env, policy, dt, params) -> EpisodeMetrics`

`policy` to dowolna funkcja `obserwacja (np.ndarray) -> 12 liczb`.

1. `robot.reset()`; zapamiętanie pozycji startowej (x, y), położeń stóp i stanu kontaktu każdej stopy.
2. Dla każdego kroku sterowania n:
   1. `obs = robot.get_observation()`, `action = policy(obs)`, `robot.apply_action(action)`,
   2. `k` × `p.stepSimulation()`,
   3. przyrost drogi stóp (odległość euklidesowa 3D między kolejnymi próbkami),
   4. odległość pozioma od startu i aktualizacja `max_distance`,
   5. kontakty stóp: zliczanie do `duty_factor` i wykrywanie postawień,
   6. warunki końca, w kolejności: ściana, kontakt korpusu z podłożem, upadek.
      Przy zakończeniu `duration = (n + 1) · k · dt`.
3. Jeśli nic nie przerwało epizodu: `TIME_LIMIT`, `duration = episode_time`.

**Wykrywanie postawień stopy.** Stan stopy (podparcie / przeniesienie) zmienia się dopiero, gdy dwie
kolejne próbki to potwierdzą: przejście w przeniesienie wymaga dwóch próbek bez kontaktu, przejście
w podparcie dwóch próbek z kontaktem. Każde przejście przeniesienie → podparcie zwiększa
`touchdowns`. Filtr usuwa pojedyncze odbicia stopy od podłoża. Stan początkowy to kontakt po resecie.

Metryki są liczone także dla kroku, w którym epizod się skończył, bo warunki końca sprawdzane są
na końcu kroku.

---

## `fitness.py`: funkcje celu

### `FitnessParams`

| Pole | Znaczenie |
|---|---|
| `time_weight` | Waga czasu w `distance_plus_time` (≥ 0) |

### Funkcje

Oznaczenia: D = `max_distance`, T = `duration`, T_max = `episode_length`, w = `time_weight`.

| `FitnessFunction` | Wartość w YAML | Funkcja | Wzór |
|---|---|---|---|
| `DISTANCE` | `distance` | `distance` | D |
| `TOES_PATH` | `toes_path` | `toes_total_path` | suma dróg stóp |
| `TIME` | `time` | `episode_time` | T |
| `DISTANCE_AND_TIME` | `distance_and_time` | `distance_and_time` | D + T |
| `F1` | `distance_x_survival` | `distance_x_survival` | D · T / T_max |
| `F2` | `distance_plus_time` | `distance_plus_time` | D + w · T |

Każda funkcja ma sygnaturę `(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float`.
Rejestr `FITNESS: dict[FitnessFunction, funkcja]` łączy wartości enuma z funkcjami; korzystają z niego
`eval_genome` i `analysis.replay`.

Dodanie funkcji celu: funkcja o powyższej sygnaturze, nowa wartość w `FitnessFunction`, wpis
w `FITNESS`; jeśli potrzebuje nowego parametru, pole w `FitnessParams` (wtedy staje się ono
wymagane w każdym pliku YAML, bo pole nie ma wartości domyślnej).

---

## `evaluation.py`: ocena genomów

| Nazwa | Opis |
|---|---|
| `_worker` | Słownik na poziomie modułu: `client`, `env`, `robot`, `config` bieżącego procesu |
| `init_worker(training_config)` | Raz na proces: `p.connect(p.DIRECT)`, `prepare_simulation`, `create_environment(..., seed)`, `Robot(spec, env.get_starting_pos(), client)`; wynik w `_worker` |
| `make_policy(net)` | `lambda obs: net.activate(list(obs))`; zamienia sieć `neat-python` w politykę dla `run_episode` |
| `eval_genome(genome, config) -> float` | `neat.nn.FeedForwardNetwork.create` → `make_policy` → `run_episode` → `FITNESS[funkcja](metrics, params)`. Sygnatura zgodna z `neat.ParallelEvaluator` |
| `eval_genomes(genomes, config)` | Wersja szeregowa dla `population.run`: ustawia `genome.fitness` każdemu genomowi; wymaga wcześniejszego `init_worker` w tym samym procesie |

Użycie w `train.py`:

```python
if workers > 1:
    with neat.ParallelEvaluator(num_workers=workers, eval_function=eval_genome,
                                initializer=init_worker, initargs=(training_config,),
                                seed=seed) as evaluator:
        winner = population.run(evaluator.evaluate, generations)
else:
    init_worker(training_config)
    winner = population.run(eval_genomes, generations)
```

Procesy robocze dostają `TrainingConfig` przez pickle (dlatego konfiguracja składa się z dataclass
i enumów). Do procesu głównego wraca tylko fitness (jedna liczba); metryki fizyczne najlepszych
genomów odtwarza później `analysis.replay`.

---

## Uwagi

- **`eval_genome` zawsze buduje `FeedForwardNetwork`**, niezależnie od `feed_forward` w pliku `.ini`.
  `analysis.replay.create_network` wybiera `RecurrentNetwork`, gdy `feed_forward = False`. Przy
  konfiguracji rekurencyjnej trening i analiza oceniałyby więc inne sieci (wyszłoby to jako
  niezerowe `fitness_mismatches`). Obecne pliki `.ini` mają `feed_forward = True`.
- **`training_config.pkl` zależy od definicji klas.** Zmiana nazwy klasy, modułu albo pola
  w dataclassach konfiguracji może uniemożliwić wczytanie starszych przebiegów z `results/`.
  `training_config.json` pozostaje czytelny niezależnie od kodu.
- `max_distance` jest maksimum w trakcie epizodu, więc robot, który odszedł i wrócił, dostaje pełny
  dystans. Odległość liczona jest od pozycji po stabilizacji, w dowolnym kierunku (arena kwadratowa,
  start w środku).
- `distance_and_time` to szczególny przypadek `distance_plus_time` z w = 1.
- `time_weight` jest wymagane w każdym pliku YAML, choć używa go tylko `distance_plus_time`.
- `calculate_stride_params` leży w `config.py`, choć nie dotyczy konfiguracji; testy traktują ją
  jako funkcję pomocniczą.
- Kontakt łydki z podłożem tuż nad stopą też jest `BODY_CONTACT`: warunek sprawdza tylko, czy
  ogniwo jest stopą.

Testy: `tests/training/test_config.py`, `test_episode.py`, `test_fitness.py`, `test_evaluation.py`;
`tests/scripts/test_train.py` (cały przebieg treningu).
