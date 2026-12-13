# `neat_walking_robot.training`

Pliki w `src/neat_walking_robot/training/`:

| Moduł | Zawartość |
|---|---|
| `config.py` | `TrainingConfig`, wczytywanie konfiguracji z YAML, zapis i odczyt konfiguracji przebiegu |
| `goals.py` | Zadanie z celem: `GoalParams`, `GoalTracker`, `NoGoal`, `create_goal_tracker`, `generation_goal_seed` |
| `episode.py` | `EpisodeParams`, `EpisodeMetrics`, `EndReason`, pętla epizodu `run_episode` |
| `fitness.py` | `FitnessParams`, funkcje celu, `FitnessFunction`, rejestry `FITNESS` i `GOAL_FITNESS` |
| `evaluation.py` | Ocena genomów: `init_worker`, `eval_genome`, `eval_genomes`, `make_policy` |

Zależności wewnątrz podpakietu: `episode` → `goals`; `fitness` → `episode`;
`config` → `episode`, `fitness`, `goals`; `evaluation` → `config`, `episode`, `fitness`.
Wewnątrz pakietu `goals` importuje się z `neat_walking_robot.training.goals` (import przez
`neat_walking_robot.training` w `episode.py` dałby import cykliczny).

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
| `episode_params` | `EpisodeParams` (z `goal: GoalParams \| None`) | sekcja `episode` |
| `fitness_params` | `FitnessParams` | `fitness.params` |
| `fitness_function` | `FitnessFunction` | `fitness.function` |
| `neat_config_path` | `Path` | ustawia `train.py` (patrz niżej) |
| `seed` | `int` | argument `--seed` skryptu |

### Format pliku YAML

Plik ma dokładnie pięć sekcji: `simulation`, `environment`, `robot`, `episode`, `fitness`. Brak
sekcji albo nieznana sekcja kończy się `ValueError`. Przykład (`configs/train/tconfig_goal_a30.yaml`):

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
  overrides: {}                   # np. {use_fixed_base: true, start_height: 1.0}

episode:
  episode_time: 30                # s
  k: 8                            # kroki fizyki na jedną akcję
  end_on_body_contact: false      # opcjonalne, domyślnie true
  goal: {distance: 5.0, max_turn_angle: 0.523599, reach_radius: 0.3, wall_margin: 1.0,
         new_goals_every_generation: True}   # opcjonalne; brak = zadanie z celem wyłączone

fitness:
  function: goal_progress_x_height
  params: {goal_bonus: 0.05, height_low: 0.13, height_high: 0.25}
```

Zasady sprawdzania:

| Sekcja | Klucze dozwolone | Klucze wymagane | Uwagi |
|---|---|---|---|
| `simulation` | `physics_frequency`, `gravity`, `num_solver_iterations` | wszystkie trzy (brak daje `KeyError`) | |
| `environment` | `type` i pola klasy parametrów **dowolnego** typu środowiska | `type` i pola bez wartości domyślnej w klasie parametrów wybranego typu | klucze innego typu są ignorowane (np. pola terenu w pliku płaskiej areny); klucz nienależący do żadnego typu to błąd; listy są zamieniane na krotki |
| `robot` | `spec`, `overrides` | `spec` | `overrides` przez `dataclasses.replace`; nieznane pole daje `TypeError` |
| `episode` | `episode_time`, `k`, `end_on_body_contact`, `goal` | `episode_time`, `k` | `end_on_body_contact` musi być wartością logiczną YAML (`true`/`false`); napis `"false"` jest odrzucany |
| `episode.goal` | pola `GoalParams` | `distance`, `max_turn_angle` | musi być słownikiem (także pusty `goal:` jest błędem); przy wczytaniu budowany jest próbny `GoalTracker` z rozmiarem areny i `start_pos`, więc za duże `distance` albo start poza obszarem celów kończą się błędem przed uruchomieniem przebiegu |
| `fitness` | `function`, `params` | oba (brak daje `KeyError`) | `params` przekazywane do `FitnessParams`; wszystkie pola mają wartości domyślne, więc `params: {}` jest poprawne; funkcja z `GOAL_FITNESS` bez `episode.goal` to `ValueError` |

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

## `goals.py`: zadanie z celem

Zadanie daje robotowi informację o kierunku: punkt docelowy leży w odległości `distance` od
poprzedniego celu, a po jego osiągnięciu stawiany jest następny. Kąt α = `max_turn_angle` jest
pokrętłem programu nauczania: α = 0 to cele na linii prostej, α = π dowolny kierunek.

### `GoalParams`

`@dataclass(frozen=True, kw_only=True)`

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `distance` | wymagane | Odległość między kolejnymi celami [m], > 0 |
| `max_turn_angle` | wymagane | Największy skręt między kolejnymi odcinkami trasy [rad], w [0, π] |
| `reach_radius` | `0.3` | Cel jest osiągnięty, gdy korpus jest bliżej niż ten promień [m]; w (0, `distance`) |
| `wall_margin` | `1.0` | Najmniejsza odległość celu od ogrodzenia [m], ≥ 0 |
| `new_goals_every_generation` | `False` | Każde pokolenie dostaje własne cele (ziarno `generation_goal_seed`) |

### `GoalTracker(params, arena_size)`

`arena_size = (track_length, track_width)`; arena wyśrodkowana w (0, 0). Cele mogą leżeć tylko w
|x| ≤ L/2 − `wall_margin`, |y| ≤ W/2 − `wall_margin`. Konstruktor odrzuca (`ValueError`) margines
bez miejsca na cele i `distance` większe od połowy krótszego boku dozwolonego obszaru (wtedy
wykonalny cel nie jest gwarantowany).

| Metoda / atrybut | Opis |
|---|---|
| `reset(start, heading, seed)` | Nowy epizod: nowy `np.random.default_rng(seed)`, pierwszy cel w odległości `distance` od startu w kierunku `heading` + U(−α, α). Start poza dozwolonym obszarem: `ValueError` |
| `observation(x, y, yaw) -> np.ndarray` | Jednostkowy wektor od korpusu do celu w poziomym układzie korpusu (obrót o −yaw): [przód, lewo]; [0, 0], gdy robot stoi dokładnie w celu |
| `update(x, y) -> (progress, reached)` | Postęp względem celu aktywnego w ostatniej akcji: zmniejszenie odległości [m], ujemne przy oddalaniu się. Cel jest zaliczony przy odległości ≤ `reach_radius`; następny cel wstawiany jest **po** pomiarze postępu, więc zmiana celu nie liczy się jako oddalenie. Najwyżej jeden cel na wywołanie |
| `goal` | Aktywny cel (ostatni na liście) |
| `goals`, `goals_reached` | Wszystkie postawione cele epizodu i liczba zaliczonych |

Kolejny cel = poprzedni cel + `distance` w kierunku poprzedniego odcinka + U(−α, α). Jeśli 100
losowań wypada poza dozwolonym obszarem, wybierany jest najmniejszy skręt (kierunki co 0,5°), przy
którym cel się mieści; przy remisie stronę wybiera generator. Cele są losowane względem poprzedniego
celu, nie pozycji robota, więc ciąg celów zależy tylko od ziarna, startu, kursu startowego i areny:
wszystkie genomy pokolenia gonią te same cele.

### Pozostałe nazwy

| Nazwa | Opis |
|---|---|
| `NoGoal` | Ten sam interfejs co `GoalTracker`; obserwacja [0, 0], postęp 0, nigdy nie zalicza celu |
| `create_goal_tracker(params, arena_size)` | `GoalTracker` dla parametrów, `NoGoal` dla `None` |
| `generation_goal_seed(run_seed, generation)` | `run_seed · 100 000 + generation`: ziarno celów pokolenia, wspólne dla jego genomów, różne między przebiegami |
| `GOAL_OBSERVATION_SIZE` | 2 (liczba wartości dokładanych do obserwacji) |

---

## `episode.py`: epizod i metryki

### `EpisodeParams`

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `episode_time` | wymagane | Nominalna długość epizodu [s], > 0 |
| `k` | wymagane | Liczba kroków fizyki na jedną akcję sieci, > 0 |
| `goal` | `None` | `GoalParams` albo `None` (zadanie z celem wyłączone) |
| `end_on_body_contact` | `True` | Czy kontakt podłoża z inną częścią robota niż stopa kończy epizod |

Liczba kroków sterowania: `round(episode_time / (k · dt))`; częstotliwość sterowania: 1 / (k · dt).
Obecne serie na płaskim terenie używają `end_on_body_contact: false`.

### `EndReason`

| Wartość | Kiedy |
|---|---|
| `BODY_CONTACT` | podłoże dotknęło ogniwa, które nie jest stopą (korpus, biodro, udo, łydka); tylko przy `end_on_body_contact` |
| `WALL` | robot dotknął którejś ze ścian |
| `FALL` | \|roll\| lub \|pitch\| korpusu > `robot.fall_threshold` |
| `TIME_LIMIT` | minął cały `episode_time` |

### `EpisodeMetrics`

| Pole | Znaczenie |
|---|---|
| `max_distance` | Największa odległość pozioma (x, y) korpusu od pozycji startowej w trakcie epizodu [m]; maksimum, nie odległość końcowa |
| `toes_path_lengths` | `{stopa: droga [m]}`: droga każdej stopy osobno, próbkowana po każdym kroku sterowania |
| `duty_factor` | `{stopa: ułamek próbek z kontaktem}` (0–1) |
| `touchdowns` | `{stopa: liczba postawień stopy}` (z filtrem, patrz niżej) |
| `end_reason` | `EndReason` |
| `episode_length` | Nominalna długość epizodu (`episode_time`) [s] |
| `duration` | Rzeczywisty czas trwania epizodu [s]; wielokrotność `k · dt` |
| `number_of_steps` | **Zaplanowana** liczba akcji; mianownik średnich w funkcjach celu |
| `body_contact_detection_list` | Dla każdej wykonanej akcji: czy ogniwo inne niż stopa dotykało podłoża |
| `body_height_list` | Wysokość korpusu nad podłożem w każdej akcji: z korpusu − `env.get_ground_level(x, y)` [m] |
| `forward_velocity_list` | Prędkość w kierunku kursu korpusu: przemieszczenie w akcji rzutowane na (cos yaw, sin yaw), ÷ (k · dt) [m/s] |
| `radial_velocity_list` | Przyrost odległości od startu w akcji ÷ (k · dt) [m/s] |
| `goal_progress_list` | Postęp w kierunku aktywnego celu ÷ (k · dt) [m/s]; zera bez zadania z celem |
| `goals_reached` | Liczba zaliczonych celów |
| `goals` | Lista wszystkich celów postawionych w epizodzie |

`__str__` drukuje metryki razem z udziałem kontaktu korpusu, średnią wysokością i średnimi
prędkościami (używa go `scripts/replay.py`).

### `run_episode(robot, env, policy, dt, params, goal_seed=0) -> EpisodeMetrics`

`policy` to dowolna funkcja `obserwacja (np.ndarray) -> 12 liczb`.

1. `robot.reset()`; zapamiętanie pozycji i kursu startowego, położeń stóp i stanu kontaktu każdej stopy;
   `create_goal_tracker(params.goal, rozmiar areny)` i `reset(start, kurs, goal_seed)`.
2. Dla każdego kroku sterowania n:
   1. `obs = [robot.get_observation(), tracker.observation(x, y, yaw)]` (32 wartości; pozycja i kurs z końca
      poprzedniej akcji), `action = policy(obs)`, `robot.apply_action(action)`,
   2. `k` × `p.stepSimulation()`,
   3. przyrost drogi każdej stopy (odległość euklidesowa 3D między kolejnymi próbkami),
   4. `tracker.update(x, y)` i postęp [m/s],
   5. odległość pozioma od startu i aktualizacja `max_distance`, wysokość korpusu, prędkość do przodu,
      prędkość radialna,
   6. kontakty stóp: zliczanie do `duty_factor` i wykrywanie postawień,
   7. kontakt korpusu z podłożem (zapis do listy; koniec epizodu tylko przy `end_on_body_contact`),
      potem kontakt ze ścianą, potem przechył. Przy zakończeniu `duration = (n + 1) · k · dt`.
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

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `goal_bonus` | `0.0` | Premia za każdy zaliczony cel w GP; w [0, 1] |
| `height_low` | `0.13` | Wysokość korpusu, poniżej której krok nie daje nagrody [m] |
| `height_high` | `0.25` | Wysokość, od której krok daje pełną nagrodę [m]; 0 ≤ `height_low` < `height_high` |

### Współczynnik postawy

Funkcje oparte na prędkości mnożą wielkość chwilową przez współczynnik postawy kroku t
(`_posture_score`):

s_t = clip((h_t − h_low) / (h_high − h_low), 0, 1) · (1 − c_t)

gdzie h_t to wysokość korpusu, a c_t ∈ {0, 1} kontakt korpusu z podłożem. Suma po wykonanych krokach
jest dzielona przez **zaplanowaną** liczbę kroków N (`number_of_steps`), więc kroki po przedwczesnym
końcu liczą się jako 0.

### Funkcje

Oznaczenia: D = `max_distance`, v_t^przód, v_t^rad, ṗ_t = kolejne elementy `forward_velocity_list`,
`radial_velocity_list`, `goal_progress_list`, n_cel = `goals_reached`.

| `FitnessFunction` | Wartość w YAML | Funkcja | Wzór |
|---|---|---|---|
| `DISTANCE` | `distance` | `distance` | D |
| `TOES_PATH` | `toes_path` | `toes_total_path` | suma dróg czterech stóp |
| `FR_TOE`, `FL_TOE`, `RR_TOE`, `RL_TOE` | `FR_toe_path`, `FL_toe_path`, `RR_toe_path`, `RL_toe_path` | `fr_toe_path`, … | droga jednej stopy |
| `FRONT_TOES` | `front_toes_path` | `front_toes_path` | FR + FL |
| `REAR_TOES` | `rear_toes_path` | `rear_toes_path` | RR + RL |
| `DH` | `distance_x_height` | `distance_x_height` | D · (1/N) Σ s_t |
| `VH` | `velocity_x_height` | `velocity_x_height` | (1/N) Σ s_t · v_t^przód |
| `VR` | `radial_velocity_x_height` | `radial_velocity_x_height` | (1/N) Σ s_t · v_t^rad |
| `GP` | `goal_progress_x_height` | `goal_progress_x_height` | (1/N) Σ s_t · ṗ_t + `goal_bonus` · n_cel |

Każda funkcja ma sygnaturę `(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float`.
Rejestr `FITNESS: dict[FitnessFunction, funkcja]` łączy wartości enuma z funkcjami; korzystają z niego
`eval_genome` i `analysis.replay`. Zbiór `GOAL_FITNESS = {GP}` zawiera funkcje wymagające zadania
z celem (sprawdza to `load_training_config`).

Skala GP: przy chodzie prosto do celów z prędkością v i wysokością ≥ `height_high` pierwszy człon
równa się v, a każdy cel dodaje `goal_bonus`; przy v = 0,6 m/s, 30 s i celach co 5 m to ok.
0,6 + 3 · 0,05. Premia nie ma bramki postawy: cel osiągnięty pełzaniem też się liczy.

Dodanie funkcji celu: funkcja o powyższej sygnaturze, nowa wartość w `FitnessFunction`, wpis
w `FITNESS` (i w `GOAL_FITNESS`, jeśli wymaga celu); nowy parametr jako pole `FitnessParams`
z wartością domyślną, żeby starsze pliki YAML i pickle dalej się wczytywały.

---

## `evaluation.py`: ocena genomów

| Nazwa | Opis |
|---|---|
| `_worker` | Słownik na poziomie modułu: `client`, `env`, `robot`, `config` bieżącego procesu |
| `init_worker(training_config)` | Raz na proces: `p.connect(p.DIRECT)`, `prepare_simulation`, `create_environment(..., seed)`, `Robot(spec, env.get_starting_pos(), client)`; wynik w `_worker` |
| `make_policy(net)` | `lambda obs: net.activate(list(obs))`; zamienia sieć `neat-python` w politykę dla `run_episode` |
| `eval_genome(genome, config, goal_seed=None) -> float` | `neat.nn.FeedForwardNetwork.create` → `make_policy` → `run_episode` z ziarnem celów (`goal_seed`, a gdy `None`: ziarno przebiegu) → `FITNESS[funkcja](metrics, params)`. Sygnatura zgodna z `neat.ParallelEvaluator` |
| `eval_genomes(genomes, config, goal_seed=None)` | Wersja szeregowa dla `population.run`: ustawia `genome.fitness` każdemu genomowi; wymaga wcześniejszego `init_worker` w tym samym procesie |

`train.py` przed każdym pokoleniem podstawia `eval_function = partial(eval_genome, goal_seed=...)`
z ziarnem `generation_goal_seed(seed, generation)`, jeśli włączono `new_goals_every_generation`
([scripts.md](../scripts.md#trainpy)). Procesy robocze dostają `TrainingConfig` przez pickle (dlatego
konfiguracja składa się z dataclass i enumów). Do procesu głównego wraca tylko fitness (jedna liczba);
metryki fizyczne najlepszych genomów odtwarza później `analysis.replay`.

---

## Uwagi

- **`eval_genome` i `scripts/replay.py` zawsze budują `FeedForwardNetwork`**, niezależnie od
  `feed_forward` w pliku `.ini`. `analysis.replay.create_network` wybiera `RecurrentNetwork`, gdy
  `feed_forward = False`. Przy konfiguracji rekurencyjnej trening i analiza oceniałyby więc inne sieci
  (wyszłoby to jako niezerowe `fitness_mismatches`). Obecne pliki `.ini` mają `feed_forward = True`.
- **`training_config.pkl` zależy od definicji klas.** Zmiana nazwy klasy, modułu albo pola
  w dataclassach konfiguracji może uniemożliwić wczytanie starszych przebiegów z `results/`.
  `training_config.json` pozostaje czytelny niezależnie od kodu. Pickle z Windowsa zawiera
  `WindowsPath`, więc na Linuksie wymaga podmiany `pathlib.WindowsPath = pathlib.PosixPath`.
- `max_distance` jest maksimum w trakcie epizodu, więc robot, który odszedł i wrócił, dostaje pełny
  dystans. Odległość liczona jest od pozycji po stabilizacji, w dowolnym kierunku.
- Wysokość korpusu to odległość pionowa środka korpusu od podłoża; na pochyłości (krater) jest
  większa od odległości prostopadłej.
- Prędkość do przodu (VH) jest liczona względem kursu korpusu, a nie stałego kierunku w świecie:
  chód po okręgu jest w pełni nagradzany.
- Premia `goal_bonus` przy małym postępie (początek ewolucji) może dominować nad członem prędkości:
  jeden cel osiągnięty pełzaniem daje 0,05, a typowy postęp wczesnych genomów to 0,02–0,03.
- `calculate_stride_params` leży w `config.py`, choć nie dotyczy konfiguracji; testy traktują ją
  jako funkcję pomocniczą.
- Kontakt łydki z podłożem tuż nad stopą też jest kontaktem korpusu: warunek sprawdza tylko, czy
  ogniwo jest stopą. Kontakt ze ścianą nie jest kontaktem korpusu (sprawdzany jest tylko kontakt
  z `env.ground`).

Testy: `tests/training/test_config.py`, `test_goals.py`, `test_episode.py`, `test_fitness.py`,
`test_evaluation.py`; `tests/scripts/test_train.py` (cały przebieg treningu).
