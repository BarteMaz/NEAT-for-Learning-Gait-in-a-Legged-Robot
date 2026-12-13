# `neat_walking_robot.robot`

Pliki: `robot.py` (specyfikacja, klasa `Robot`), `joints.py` (inspekcja stawów) w `src/neat_walking_robot/robot/`

Podpakiet łączy model URDF z resztą projektu: wczytuje robota, ustawia tarcie i limity stawów,
przywraca stan początkowy przed epizodem, zamienia wyjścia sieci na sterowanie silnikami i składa
wektor obserwacji robota, który trafia na wejście sieci.

## `RobotSpec`

`@dataclass(frozen=True, kw_only=True)`. Opisuje robota niezależnie od symulacji. Wszystkie pola są
wymagane.

| Pole | Znaczenie | `A1_ROBOT_SPEC` |
|---|---|---|
| `model_path` | Ścieżka do URDF (względna względem `pybullet_data`) | `"a1/a1.urdf"` |
| `toes_links_names` | Nazwy ogniw stóp (4) | `("FR_toe", "FL_toe", "RR_toe", "RL_toe")` |
| `rest_position` | Pozycja spoczynkowa: `{nazwa stawu: kąt [rad]}` | biodra 0,0; uda 0,8; łydki −1,5 |
| `stabilization_time` | Liczba kroków fizyki na ustabilizowanie robota po resecie | 120 (0,25 s przy 480 Hz) |
| `start_height` | Wysokość korpusu nad podłożem przy wczytaniu [m] | 0,32 |
| `use_fixed_base` | Korpus przytwierdzony do świata (seria diagnostyczna, testy stawów) | `False` |
| `toes_friction` | Tarcie boczne stóp | 0,8 |
| `body_friction` | Tarcie boczne korpusu i pozostałych ogniw | 0,5 |
| `max_joint_velocity` | Zakres prędkości docelowej stawu ±v_max [rad/s]; także dzielnik prędkości w obserwacji | 21,0 |
| `max_joint_effort` | Maksymalny moment silnika [N·m] | 33,5 |
| `fall_threshold` | Próg przechyłu (roll lub pitch) uznawanego za upadek [rad] | 0,8 (≈ 45,8°) |
| `roll_and_pitch_scale` | Dzielnik kątów roll i pitch w obserwacji [rad] | 0,8 |

`max_joint_velocity` i `max_joint_effort` są wspólne dla wszystkich 12 stawów. Limity momentu
i prędkości zapisane w `a1.urdf` są inne i różnią się między stawami (patrz tabela niżej); kod używa
z URDF tylko **zakresów kątów**. Pole `base_velocity_scale` usunięto 2026-12-10 razem z prędkością
kątową korpusu w obserwacji.

W pliku YAML treningu robot jest wybierany po nazwie (`robot.spec: a1`, słownik
`training.config.ROBOT_SPECS`), a pojedyncze pola można nadpisać w `robot.overrides`
(np. `{use_fixed_base: true, start_height: 1.0}` w serii diagnostycznej).

Bullet łączy tarcie dwóch ciał przez iloczyn ([physics.md](../physics.md)), więc przy tarciu
podłoża 1,0 stopa ma efektywne tarcie 0,8 (guma na suchym betonie), a korpus 0,5.

### Stawy A1 i limity

Robot ma 12 stawów obrotowych, po trzy na nogę: biodro (`hip`, oś x), udo (`upper`, oś y), łydka
(`lower`, oś y). Kolejność nóg: FR (prawa przednia), FL, RR, RL.

| Staw | Zakres kąta używany w projekcie [rad] | Źródło zakresu | Moment / prędkość w URDF |
|---|---|---|---|
| `*_hip_joint` | −0,803 … 0,803 | URDF | 20 N·m / 52,4 rad/s |
| `*_upper_joint` | −1,047 … 1,789 (102,5°) | dolny z URDF, górny nadpisany w `Robot.__init__` | 55 N·m / 28,6 rad/s |
| `*_lower_joint` | −2,697 … −0,916 | URDF | 55 N·m / 28,6 rad/s |

Od 2026-12-10 górny limit uda jest ograniczony do 102,5° (12,5° nad poziomem do tyłu) zamiast 240°
z URDF. Stary limit pozwalał przełożyć nogę nad grzbiet, co wykorzystywali zwycięzcy wcześniejszych
serii. Kąt 0 uda oznacza udo pionowo w dół, kąt dodatni: udo do tyłu. Stopy (`*_toe`) są przyłączone
stawami stałymi (`*_toe_fixed`).

## `Robot`

`Robot(spec: RobotSpec, start_pos: list[float], client_id: int)`

### Konstrukcja

1. `p.loadURDF(model_path, useFixedBase=..., flags=URDF_USE_INERTIA_FROM_FILE)` w punkcie
   `start_pos + [0, 0, start_height]`. `start_pos` zwykle pochodzi z `env.get_starting_pos()`,
   więc zawiera już wysokość podłoża.
2. Korpus (ogniwo −1): tarcie `body_friction`, tłumienie liniowe i kątowe wyzerowane
   (domyślnie PyBullet stosuje 0,04).
3. Zapamiętanie pozycji wczytania jako `reset_base_position`.
4. Sprawdzenie nazw: każda nazwa z `toes_links_names` musi być ogniwem, a każdy klucz
   `rest_position` stawem modelu; inaczej `ValueError` z listą dostępnych nazw.
5. Przejście po wszystkich stawach URDF: stopy dostają `toes_friction`, pozostałe ogniwa
   `body_friction`; dla stawów obrotowych zapisywane są indeks, zakres kąta i zakres
   prędkości ±`max_joint_velocity`. Stawom pasującym do wzorca `.*_upper_joint` górny limit
   ustawiany jest na 102,5° wywołaniem `p.changeDynamics(jointLowerLimit=..., jointUpperLimit=...)`,
   a ten sam zakres trafia do `moving_joints_position_limits`.
6. `moving_joints`: krotka nazw stawów obrotowych w kolejności z URDF (FR hip, FR upper, FR lower,
   FL …, RR …, RL …). Ta kolejność wyznacza znaczenie wyjść sieci i części wejść.
7. `reset()`.

### Atrybuty

| Atrybut | Znaczenie |
|---|---|
| `client_id`, `robot_id` | Serwer i identyfikator ciała |
| `moving_joints` | Krotka nazw 12 stawów sterowanych (kolejność wyjść sieci) |
| `moving_joints_id` | `{nazwa stawu: indeks}` |
| `moving_joints_position_limits` | `{nazwa stawu: [dolny, górny]}` [rad]; dla ud górny 102,5° |
| `moving_joints_velocity_limits` | `{nazwa stawu: [−v_max, v_max]}` [rad/s] |
| `toes_links_id` | `{nazwa stopy: indeks ogniwa}` |
| `reset_base_position` | Pozycja korpusu przy wczytaniu; do niej wraca `reset()` |
| `start_base_position`, `start_base_orientation` | Pozycja i orientacja korpusu **po** stabilizacji; od tej pozycji liczony jest dystans, a z orientacji kurs startowy zadania z celem |
| pola specyfikacji | `rest_position`, `start_height`, `stabilization_time`, `fall_threshold`, `max_joint_velocity`, `max_joint_effort`, … skopiowane z `RobotSpec` |

### `reset() -> None`

1. Korpus wraca do `reset_base_position` z orientacją jednostkową (poziomo, przodem w kierunku +x),
   prędkości liniowa i kątowa są zerowane.
2. Każdy staw sterowany jest ustawiany na kąt z `rest_position` z zerową prędkością, a silnik
   przełączany na `POSITION_CONTROL` (cel: pozycja spoczynkowa, `positionGain = 0.1`, siła
   `max_joint_effort`), żeby utrzymał pozę.
3. `stabilization_time` kroków fizyki: robot opada na podłoże i się uspokaja.
4. Zapis `start_base_position` i `start_base_orientation`.

`run_episode` wywołuje `reset()` na początku każdego epizodu, więc każdy genom startuje z tego
samego stanu.

### `apply_action(values) -> None`

Przyjmuje 12 liczb (wyjścia sieci, w kolejności `moving_joints`). Każdą obcina do [−1, 1]
i liniowo przelicza na prędkość docelową (`scale_to_velocity`):

v = v_min + (a + 1)/2 · (v_max − v_min), czyli przy symetrycznym zakresie v = a · `max_joint_velocity`

Następnie jedno wywołanie `p.setJointMotorControlArray(..., VELOCITY_CONTROL, targetVelocities, forces)`
z siłą `max_joint_effort` dla każdego stawu. W trybie `VELOCITY_CONTROL` Bullet dąży do prędkości
docelowej, ale nie przekracza podanego momentu. Polecenie obowiązuje do następnego wywołania,
czyli przez `k` kroków fizyki.

### `get_observation() -> np.ndarray` (30 wartości)

| Indeksy | Zawartość | Normalizacja |
|---|---|---|
| 0–11 | Kąty 12 stawów (kolejność `moving_joints`) | `scale_to_neat_input`: zakres stawu → [−1, 1] |
| 12–23 | Prędkości 12 stawów | ÷ `max_joint_velocity` |
| 24–25 | Roll i pitch korpusu (z kwaternionu, kąty Eulera) | ÷ `roll_and_pitch_scale` |
| 26–29 | Kontakt stóp FR, FL, RR, RL | 0 lub 1 |

Wejście sieci ma 32 wartości: `run_episode` dokłada na końcu (indeksy 30–31) jednostkowy wektor
do celu w poziomym układzie korpusu (przód, lewo) z `GoalTracker.observation`, a bez zadania
z celem [0, 0] ([training.md](training.md#goalspy-zadanie-z-celem)). Liczba wejść musi się zgadzać
z `num_inputs = 32` w pliku `.ini` NEAT, a liczba wyjść z `num_outputs = 12`.

Obserwacja nie zawiera odchylenia (yaw), prędkości liniowej, wysokości korpusu, prędkości kątowej
korpusu (usunięta 2026-12-10) ani sygnałów fazy (usunięte 2026-11-27).

### Metody pomocnicze

| Metoda | Zwraca |
|---|---|
| `set_link_friction(link_id, friction)` | Ustawia `lateralFriction` ogniwa |
| `get_toes_contact_points()` | `{nazwa stopy: 0 lub 1}`: 1, jeśli stopa ma jakikolwiek punkt kontaktu |
| `get_toes_world_position()` | `{nazwa stopy: (x, y, z)}`: położenie ogniwa stopy w świecie (`getLinkState(...)[0]`, środek masy ogniwa) |
| `get_joints_state()` | `{nazwa stawu: (kąt, prędkość)}` dla stawów sterowanych |

### Funkcje modułu

| Funkcja | Wzór |
|---|---|
| `scale_to_velocity(value, velocity_range)` | clip(value, −1, 1), potem [−1, 1] → [v_min, v_max] |
| `scale_to_neat_input(angle, scaled_range)` | 2 · (angle − lo)/(hi − lo) − 1, czyli [lo, hi] → [−1, 1] (bez obcinania) |

## `joints.py`: inspekcja modelu

Narzędzia do oglądania struktury URDF (używane w konstruktorze `Robot`, w testach i w ćwiczeniach).

| Nazwa | Opis |
|---|---|
| `JointType` | `IntEnum` typów stawów PyBullet: `FIXED`, `PRISMATIC`, `REVOLUTE`, `SPHERICAL`, `PLANAR` |
| `ShapeType` | `IntEnum` kształtów kolizyjnych: `SPHERE`, `BOX`, `CYLINDER`, `MESH`, `CAPSULE` |
| `JointInfo` | Niezmienna dataclassa: indeks, nazwa, typ i oś stawu, `q_index`, limity kąta, momentu i prędkości z URDF, rodzic (indeks i nazwa), nazwa ogniwa, jego kształty kolizyjne, masa i tarcie. `__str__` drukuje limity w stopniach albo `None`, gdy dolny > górny (konwencja PyBullet dla stawu bez limitu) |
| `get_joint_info(robot_id, joint_id, client_id) -> JointInfo` | Informacje o jednym stawie i ogniwie, które za nim idzie (`getJointInfo`, `getDynamicsInfo`, `getCollisionShapeData`); rodzicem stawu o `parent_index == -1` jest korpus |
| `get_joints_info(robot_id, client_id) -> dict[int, JointInfo]` | Wszystkie stawy, klucz = indeks |
| `total_mass(robot_id, client_id) -> float` | Suma mas ogniw i korpusu [kg] |
| `joint_table(robot_id, client_id)` | Drukuje `JointInfo` wszystkich stawów |

## Przykład

```python
import pybullet as p
from neat_walking_robot.environments import BaseEnvironmentData, EnvironmentType, create_environment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot, total_mass
from neat_walking_robot.simulation import SimulationData, connect_and_configure_simulation

client = connect_and_configure_simulation(SimulationData(dt=1 / 480))
env = create_environment(EnvironmentType.FLAT, BaseEnvironmentData(
    track_length=10, track_width=10, wall_height=1, wall_thickness=0.2,
    ground_thickness=0.2, friction=1.0), client, seed=1)
robot = Robot(A1_ROBOT_SPEC, env.get_starting_pos(), client)

obs = robot.get_observation()          # shape (30,)
robot.apply_action([0.0] * 12)         # wszystkie stawy: prędkość docelowa 0
p.stepSimulation(physicsClientId=client)
print(robot.moving_joints, total_mass(robot.robot_id, client))
```

## Uwagi

- **`getJointInfo` po `changeDynamics` nadal zwraca limity z URDF** (240° dla uda). Narzędzia
  z `joints.py` pokazują więc stary limit; obowiązujący zakres jest w `moving_joints_position_limits`.
- Wartość 102,5° występuje w `robot.py` dwa razy (`np.deg2rad(102.5)`) i nie ma odpowiadającego
  pola w `RobotSpec`; zmiana limitu wymaga zmiany kodu w obu miejscach.
- Po `reset()` silniki pozostają w `POSITION_CONTROL` aż do pierwszego `apply_action`.
  `run_episode` wywołuje `apply_action` od razu w pierwszym kroku, więc w treningu nie ma to znaczenia,
  ale przy ręcznym użyciu klasy robot „trzyma pozę”, dopóki nie dostanie akcji.
- `get_toes_contact_points` liczy kontakt stopy z **dowolnym** ciałem, także ze ścianą.
- Wartości obserwacji nie są obcinane: prędkości stawów mogą przekraczać ±1 (ruch bierny, uderzenia),
  a kąty minimalnie wychodzić poza [−1, 1], jeśli solver przekroczy limit stawu.
- Zwycięzcy przebiegów sprzed 2026-12-10 (33 wejścia, limit uda 240°) nie odtworzą się z bieżącego
  kodu; stan sprzed zmian jest na gałęzi `archive/old_observation_vector`.
- Ustawienie `start_height` za nisko wstawi robota w podłoże; na terenie nierównym zapas daje płaskie
  pole startowe (`buffer_space`) wokół punktu startu.
- Model A1 i jego limity pochodzą z `pybullet_data` w wersji z pakietu `pybullet-arm64` 3.2.8.

Testy: `tests/robot/test_robot.py`, `tests/robot/test_joints.py`.
