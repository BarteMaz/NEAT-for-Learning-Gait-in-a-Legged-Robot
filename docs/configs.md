# Konfiguracje (`configs/`)

Dwa rodzaje plików: konfiguracja NEAT (`configs/neat/*.ini`, format `neat-python`) i konfiguracja
treningu (`configs/train/*.yaml`, format opisany w
[training.md](neat_walking_robot/training.md#format-pliku-yaml)). `train.py` kopiuje oba pliki do
katalogu przebiegu, więc późniejsze zmiany w `configs/` nie wpływają na zapisane przebiegi.

## Pliki NEAT (`configs/neat/`)

Wspólne dla wszystkich plików:

| Grupa | Ustawienia |
|---|---|
| Sieć | `num_inputs = 32`, `num_outputs = 12`, `num_hidden = 0`, `feed_forward = True` |
| Aktywacja i agregacja | `plain_tanh` i `sum`, bez mutacji |
| Kryterium | `fitness_criterion = max`, `no_fitness_termination = True` (próg fitnessu nie kończy przebiegu), `reset_on_extinction = False` |
| Wagi i biasy | inicjalizacja N(0; 0,1), zakres ±30, mutacja z prawdopodobieństwem 0,2 o N(0; 0,5), `*_replace_rate = 0` |
| Odpowiedź neuronu | stała 1,0 (bez mutacji) |
| Struktura | `conn_add_prob = 0.5`, `conn_delete_prob = 0.1`, `node_add_prob = 0.2`, `node_delete_prob = 0.05` |
| Odległość gatunkowa | `compatibility_disjoint_coefficient = 1.0`, `compatibility_weight_coefficient = 0.5` |
| Stagnacja | `species_fitness_func = max`, `max_stagnation = 20`, `species_elitism = 2` |
| Reprodukcja | `elitism = 2`, `survival_threshold = 0.2` |

Warianty:

| Plik | `pop_size` | `initial_connection` | `enabled_mutate_rate` | `compatibility_threshold` |
|---|---|---|---|---|
| `a1.ini` | 150 | `unconnected` | 0,01 | 3,0 |
| `a1_02.ini` | 200 | `unconnected` | 0,01 | 3,0 |
| `U_t30.ini` | 200 | `unconnected` | 0 | 3,0 |
| `U_t18.ini` | 200 | `unconnected` | 0 | 1,8 |
| `FD_t30.ini` | 200 | `full_direct` | 0 | 3,0 |
| `FD_t11.ini` | 200 | `full_direct` | 0 | 1,1 |
| `PD25_t30.ini` | 200 | `partial_direct 0.25` | 0 | 3,0 |
| **`PD25_t18.ini`** | 200 | `partial_direct 0.25` | 0 | 1,8 |

Nazwy wariantów: U = start bez połączeń, FD = wszystkie połączenia wejście → wyjście,
PD25 = 25% losowych połączeń; `t` = próg specjacji. Warianty powstały w serii konfiguracji NEAT
z 2026-12-04; `PD25_t18.ini` wygrał tam i w serii z karą wysokości (2026-12-07) i jest używany we
wszystkich seriach od 2026-12-10.

## Pliki treningu (`configs/train/`)

Wszystkie: 480 Hz, `num_solver_iterations = 50`, `k = 8`, tarcie podłoża 1,0, robot `a1`.

| Plik | Arena | Robot | Epizod | Funkcja celu | Użycie |
|---|---|---|---|---|---|
| `fr_toe`, `fl_toe`, `rr_toe`, `rl_toe` | płaska 10 × 10 m | sztywna podstawa na 1 m | 10 s, koniec przy kontakcie | droga jednej stopy | seria diagnostyczna |
| `front_toes`, `rear_toes`, `all_toes` | jw. | jw. | jw. | droga pary / czterech stóp | seria diagnostyczna |
| `tconfig_radial_velocity` | płaska 200 × 200 m | swobodny | 30 s, bez końca przy kontakcie | `radial_velocity_x_height` | etap 0, VR (bez kierunku) |
| `tconfig_velocity` | jw. | jw. | jw. | `velocity_x_height` | etap 0, VX (kontrola) |
| `tconfig_goal` | jw. | jw. | jw.; cele co 5 m, α = 0 | `goal_progress_x_height`, premia 0,05 | etap 0, GP (z kierunkiem) |
| `tconfig_goal_a30` | jw. | jw. | jw.; α = 30°, nowe cele co pokolenie | jw. | etap 1 |
| `tconfig_goal_a60` | jw. | jw. | jw.; α = 60°, nowe cele co pokolenie | jw. | etap 2 (w toku) |
| `train_config` | płaska 200 × 200 m | swobodny | 30 s, bez końca przy kontakcie | `distance` | domyślny plik `train.py` |
| `train_config_rough` | nierówna 40 × 40 m (komórka 5 cm, amplituda 5 cm) | swobodny | 20 s, koniec przy kontakcie | `distance` | przykład terenu |

Pliki z zadaniem z celem mają `reach_radius: 0.3`, `wall_margin: 1.0`, a funkcje z postawą progi
wysokości `height_low: 0.13`, `height_high: 0.25`. Kąt `max_turn_angle` podaje się w radianach
(0,523599 = 30°, 1,047197 = 60°).

## Uwagi

- Domyślne argumenty `train.py` (`train_config.yaml`, `a1.ini`) wskazują pliki nieużywane w bieżących
  seriach; w praktyce oba podaje się jawnie.
- `a1.ini` i `a1_02.ini` mają `enabled_mutate_rate = 0.01` (wyłączanie połączeń), pozostałe 0.
- Zmiana `num_inputs` lub `num_outputs` unieważnia checkpointy (`restore_population` je odrzuci)
  i zapisane przebiegi.
