# `neat_walking_robot.simulation`

Plik: `src/neat_walking_robot/simulation/simulation.py`

Podpakiet ustawia parametry świata fizycznego na serwerze PyBullet: krok czasu, grawitację, liczbę
iteracji solvera i ścieżkę do modeli z `pybullet_data`. Nie tworzy żadnych obiektów w świecie.

## `SimulationData`

`@dataclass(frozen=True, kw_only=True)`

| Pole | Typ | Domyślnie | Znaczenie |
|---|---|---|---|
| `dt` | `float` | `1/240` | Krok czasu fizyki [s] (domyślna wartość Bullet) |
| `gravity` | `tuple[float, float, float]` | `(0.0, 0.0, -9.81)` | Wektor grawitacji [m/s²] |
| `num_solver_iterations` | `int` | `50` | Liczba iteracji solvera więzów (domyślna wartość Bullet) |

Walidacja (`__post_init__`, `ValueError`):

- `dt > 0`,
- `gravity` ma dokładnie 3 składowe,
- `num_solver_iterations > 0`.

W pliku YAML treningu krok czasu podaje się jako częstotliwość (`simulation.physics_frequency`),
a `load_training_config` przelicza ją na `dt = 1 / physics_frequency`. Obecne konfiguracje używają
480 Hz, czyli `dt = 1/480 s`.

## `prepare_simulation(simulation_params, client) -> None`

Konfiguruje istniejący serwer o identyfikatorze `client`:

1. `p.setAdditionalSearchPath(pybullet_data.getDataPath())`: ścieżki względne (np. `"a1/a1.urdf"`
   w `RobotSpec` albo tekstura `"checker_blue.png"` w `replay.py`) są szukane w `pybullet_data`,
2. `p.setGravity(gx, gy, gz)`,
3. `p.setPhysicsEngineParameter(fixedTimeStep=dt, numSolverIterations=..., deterministicOverlappingPairs=1)`.

`deterministicOverlappingPairs=1` sortuje pary kolizyjne, dzięki czemu wynik symulacji nie zależy
od kolejności, w jakiej Bullet je wykrył. To warunek powtarzalności fitnessu przy ponownej symulacji
genomu.

Funkcję wywołują: `training.evaluation.init_worker`, `analysis.replay.simulate_genomes`
i `scripts/replay.py`. Każde z tych miejsc samo łączy się z serwerem (`p.connect`) i samo decyduje
o trybie (`DIRECT` przy treningu i analizie, `GUI` przy podglądzie).

## `connect_and_configure_simulation(simulation_params, client_type=p.DIRECT) -> int`

Skrót: `p.connect(client_type)` + `prepare_simulation`. Zwraca identyfikator serwera.

## Przykład

```python
import pybullet as p
from neat_walking_robot.simulation import SimulationData, connect_and_configure_simulation

client = connect_and_configure_simulation(SimulationData(dt=1 / 480), client_type=p.GUI)
# ... budowa środowiska i robota ...
p.disconnect(physicsClientId=client)
```

## Uwagi

- Funkcje nie rozłączają serwera; robi to wywołujący (`p.disconnect`). `analysis.replay` robi to
  w bloku `finally`, procesy robocze treningu trzymają serwer do końca życia procesu.
- Krok czasu ustawia `fixedTimeStep` w `setPhysicsEngineParameter`; osobne `p.setTimeStep`
  nie jest potrzebne.
- Domyślne `dt = 1/240` w dataclassie różni się od wartości używanej w projekcie (1/480). Przy
  tworzeniu `SimulationData` ręcznie (testy, eksperymenty) trzeba o tym pamiętać.

Testy: `tests/simulation/test_simulation.py`.
