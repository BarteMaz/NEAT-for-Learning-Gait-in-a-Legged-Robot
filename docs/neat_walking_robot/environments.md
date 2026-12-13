# `neat_walking_robot.environments`

Pliki: `base.py`, `flat.py`, `rough.py`, `slope.py`, `factory.py` w `src/neat_walking_robot/environments/`

Środowisko to prostokątna arena wyśrodkowana w punkcie (0, 0): podłoże i cztery statyczne ściany.
Ściany pełnią rolę ogrodzenia: dotknięcie ściany kończy epizod (`EndReason.WALL`). Dostępne są trzy
rodzaje podłoża:

| Typ (`EnvironmentType`) | Wartość w YAML | Klasa | Klasa parametrów | Podłoże |
|---|---|---|---|---|
| `FLAT` | `flat_environment` | `FlatEnvironment` | `BaseEnvironmentData` | płaski prostopadłościan |
| `ROUGH` | `rough_environment` | `RoughEnvironment` | `RoughEnvironmentData` | pofałdowany teren (heightfield) z płaskim polem startowym |
| `SLOPE` | `slope_environment` | `SlopeEnvironment` | `SlopeEnvironmentData` | krater: płaskie dno, cztery zbocza, płaski teren za krawędzią |

Widoki z góry wszystkich trzech aren z robotem w punkcie startowym:
`figures/environments_2026-12-13/` (`flat_*`, `rough_*`, `slope_*`; `*_full` cała arena, `*_close`
zbliżenie na start). Teren i krater wyrenderowano z parametrami z `presentation/present_env.py`.

## Parametry wspólne: `BaseEnvironmentData`

`@dataclass(frozen=True, kw_only=True)`, plik `base.py`

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `track_length` | wymagane | Wymiar areny wzdłuż osi x [m] |
| `track_width` | wymagane | Wymiar areny wzdłuż osi y [m] |
| `wall_height` | wymagane | Wysokość górnej krawędzi ścian nad z = 0 [m] |
| `wall_thickness` | wymagane | Grubość ścian [m] |
| `ground_thickness` | wymagane | Grubość płyty podłoża (płaskie podłoże i prostopadłościany krateru) [m] |
| `friction` | wymagane | Współczynnik tarcia bocznego podłoża (`lateralFriction`) |
| `start_pos` | `(0, 0)` | Punkt startu robota (x, y) [m] |
| `lowest_ground_point` | `0.0` | Dolna krawędź ścian [m]; przy terenie z zagłębieniami musi leżeć poniżej najniższego punktu terenu |
| `buffer_space` | `0.5` | Minimalna odległość punktu startu od ściany [m]; w `RoughEnvironment` także promień płaskiego pola startowego, w `SlopeEnvironment` połowa boku dna krateru |

Walidacja (`ValueError`):

- `track_length > buffer_space` i `track_width > buffer_space`,
- `wall_height`, `wall_thickness`, `friction`, `ground_thickness` dodatnie,
- `start_pos` leży w prostokącie `|x| ≤ track_length/2 − buffer_space`, `|y| ≤ track_width/2 − buffer_space`.

## Klasa bazowa: `BaseEnvironment[ParamsT]`

`BaseEnvironment(params, client, seed)`, abstrakcyjna (`ABC`), generyczna względem klasy parametrów.

Konstruktor zapisuje `seed`, `params`, `client` i od razu buduje ściany. Atrybut `ground` ustawia
na `None`: podłoże buduje klasa pochodna **po** wywołaniu `super().__init__()`.

| Atrybut | Znaczenie |
|---|---|
| `params` | Obiekt parametrów (`BaseEnvironmentData` lub pochodna) |
| `client` | Identyfikator serwera PyBullet |
| `seed` | Ziarno; używa go tylko `RoughEnvironment` |
| `wall_left`, `wall_right` | Identyfikatory ścian bocznych (y < 0, y > 0) |
| `wall_front`, `wall_back` | Identyfikatory ścian przedniej (x > 0) i tylnej (x < 0) |
| `ground` | Identyfikator ciała podłoża (ustawia klasa pochodna) |

Metody:

| Metoda | Opis |
|---|---|
| `build_static_box(dimensions, position, color) -> int` | Statyczny prostopadłościan (masa 0) z kształtem kolizyjnym i wizualnym. Uwaga: `dimensions` to **połówki** wymiarów (`halfExtents`), `color` to RGBA |
| `build_side_walls() -> (int, int)` | Ściany wzdłuż osi x, długość `track_length`, środki w y = ±(`track_width` + `wall_thickness`)/2 |
| `build_front_and_back_wall() -> (int, int)` | Ściany wzdłuż osi y, długość `track_width`, środki w x = ±(`track_length` + `wall_thickness`)/2 |
| `get_starting_pos() -> [x, y, z]` | Punkt startu z wysokością podłoża w tym miejscu: `[start_pos.x, start_pos.y, get_ground_level(x, y)]` |
| `build_ground() -> int` | abstrakcyjna: buduje podłoże i zwraca jego identyfikator |
| `get_ground_level(x, y) -> float` | abstrakcyjna: wysokość powierzchni podłoża w punkcie (x, y) |

Ściany sięgają w pionie od `lowest_ground_point` do `wall_height` (środek w
z = (`wall_height` + `lowest_ground_point`)/2). Wewnętrzne powierzchnie ścian leżą dokładnie na
krawędziach areny: x = ±`track_length`/2, y = ±`track_width`/2.

## `FlatEnvironment`

Plik `flat.py`. Parametry: `BaseEnvironmentData`.

Podłoże to statyczny prostopadłościan `track_length × track_width × ground_thickness`, którego górna
powierzchnia leży na z = 0, z tarciem `friction`. `get_ground_level(x, y)` zwraca zawsze `0.0`.
Wszystkie obecne serie treningowe używają tej areny: 200 × 200 m (serie na płaskim terenie)
albo 10 × 10 m (seria diagnostyczna ze sztywną podstawą).

## `RoughEnvironment`

Plik `rough.py`. Parametry: `RoughEnvironmentData` (pola `BaseEnvironmentData` oraz poniższe).

| Pole | Znaczenie |
|---|---|
| `cell_size` | Rozmiar komórki siatki wysokości [m] |
| `amplitude` | Największa wysokość pagórka (i głębokość zagłębienia) [m] |
| `transition_distance` | Szerokość pierścienia, w którym płaskie pole startowe przechodzi w teren [m] |
| `n_waves` | Liczba fal sinusoidalnych składających się na teren |
| `wavelength_range` | Zakres długości fal (λ_min, λ_max) [m] |

Walidacja (oprócz walidacji bazowej):

- `amplitude > 0`, `cell_size > 0`, `transition_distance > 0`, `n_waves ≥ 1`,
- `−amplitude ≥ lowest_ground_point` (ściany muszą sięgać poniżej najgłębszego zagłębienia),
- `track_length` i `track_width` są całkowitymi wielokrotnościami `cell_size`,
- `λ_min ≤ λ_max` oraz `λ_min ≥ 4 · cell_size` (najkrótsza fala ma co najmniej 4 komórki, inaczej
  siatka jej nie odwzoruje).

### Generowanie terenu

1. **Siatka** (`make_grid`): `rows = track_length / cell_size + 1` punktów wzdłuż x,
   `cols = track_width / cell_size + 1` wzdłuż y, `np.meshgrid(..., indexing="ij")`.
2. **Suma fal** (`generate_terrain`): dla każdej z `n_waves` fal losowane są długość
   λ ~ U(λ_min, λ_max), kierunek θ ~ U(0, 2π) i faza φ ~ U(0, 2π). Amplituda fali jest równa jej
   długości, więc dłuższe fale dają wyższe pagórki:

   h(x, y) = Σ λᵢ · sin( (2π/λᵢ) · (x cos θᵢ + y sin θᵢ) + φᵢ )

   Na końcu teren jest skalowany tak, żeby max |h| = `amplitude`.
3. **Płaskie pole startowe** (`flatten_starting_space`): dla odległości r od `start_pos`
   i promienia R = `buffer_space`:

   t = clip((r − R) / `transition_distance`, 0, 1), b = smoothstep(t) = t²(3 − 2t), h' = h · b

   Wewnątrz koła o promieniu R teren jest płaski (z = 0), w pierścieniu o szerokości
   `transition_distance` łagodnie przechodzi w teren, dalej jest niezmieniony.
4. **Diagnostyka** (`count_max_slope_deg`): największe nachylenie terenu w stopniach,
   arctan(max |∇h|), zapisane w atrybucie `max_slope_deg`.
5. **Kształt kolizyjny** (`build_ground`): `GEOM_HEIGHTFIELD` z `meshScale = [cell_size, cell_size, 1]`,
   danymi w kolejności kolumnowej (`flatten(order="F")`) i flagą `GEOM_CONCAVE_INTERNAL_EDGE`
   (gładkie kontakty na wewnętrznych krawędziach trójkątów). PyBullet umieszcza heightfield tak,
   że środek zakresu wysokości wypada na z ciała, więc ciało jest przesuwane o
   `z_offset = (min h + max h) / 2`. Dzięki temu wysokości są bezwzględne, a pole startowe leży na z = 0.

### Wysokość podłoża

`get_ground_level(x, y)` rzuca promień pionowo od z = −5 do z = 5 (`p.rayTest`). Jeśli pierwszym
trafionym ciałem jest podłoże, zwraca wysokość punktu trafienia; w przeciwnym razie `-1.0`.

### Ziarno

Generator `np.random.default_rng(seed)` dostaje ziarno przebiegu (`TrainingConfig.seed`). Wszystkie
genomy jednego przebiegu chodzą po tym samym terenie, ale **każde ziarno wariantu ma inny teren**.

### Rozmiar

Liczba punktów siatki to `rows × cols`. Komentarz w `configs/train/train_config_rough.yaml` podaje
granicę ok. 2,09 mln punktów dla pamięci współdzielonej serwera `GUI`; większy teren da się
trenować w `DIRECT`, ale nie da się go odtworzyć w `replay.py`. Arena 40 × 40 m przy
`cell_size = 0.05` to 801 × 801 = 641 601 punktów.

## `SlopeEnvironment` (krater)

Plik `slope.py`. Od 2026-12-12 dawna rampa jest zastąpiona kraterem w kształcie ściętej odwróconej
piramidy o podstawach kwadratowych, wyśrodkowanym w początku areny. Środowisko nie było jeszcze
używane w treningu.

Parametry: `SlopeEnvironmentData` = `BaseEnvironmentData` + poniższe.

| Pole | Znaczenie |
|---|---|
| `slope_range` | s: rzut poziomy zbocza na oś x (i y) [m] |
| `incline` | α: nachylenie zbocza w stopniach, 0–30 |

`buffer_space` (b) to tu połowa boku płaskiego dna. Głębokość krateru h = s · tan α jest wyliczana;
dno leży na z = 0, krawędź i płaski teren za nią na z = h.

Walidacja (oprócz walidacji bazowej, `ValueError`):

- arena kwadratowa (`track_length == track_width`),
- 0 ≤ `incline` ≤ 30,
- `wall_height > h`,
- start na dnie: |x₀|, |y₀| ≤ `buffer_space`,
- `slope_range > 0`,
- `slope_range + buffer_space < track_length / 2` (krater mieści się w arenie).

### Geometria

Podłoże jest jednym ciałem złożonym z dziewięciu prostopadłościanów (`createCollisionShapeArray`):
kwadratowe dno, cztery zbocza (wznoszące się na zewnątrz w kierunkach ±x i ±y) i cztery pasy
płaskiego terenu między krawędzią krateru a ścianami. Każde zbocze ma pełną szerokość 2(b + s);
w narożnych kwadratach dwa zbocza się nakładają, a górna powierzchnia ich sumy to maksimum dwóch
płaszczyzn, czyli dokładnie skos naroża. Środek zbocza leży połowę grubości płyty pod środkiem jego
górnej krawędzi, wzdłuż normalnej do zbocza, a pół-długość zbocza wzdłuż spadku to s / (2 cos α)
(z poprawką na grubość płyty).

Wysokość podłoża (`get_ground_level`) liczona jest analitycznie (odległość Czebyszewa, kwadratowe
poziomice):

z(x, y) = tan α · clip( max(|x|, |y|) − b, 0, s )

## Fabryka: `factory.py`

| Nazwa | Opis |
|---|---|
| `EnvironmentType` | `Enum` z wartościami tekstowymi używanymi w YAML (`environment.type`) |
| `_REGISTRY` | `EnvironmentType → (klasa środowiska, klasa parametrów)` |
| `create_environment(env_type, env_data, client, seed) -> BaseEnvironment` | Tworzy środowisko. Rzuca `TypeError`, jeśli `type(env_data)` nie jest **dokładnie** klasą parametrów przypisaną do typu (podklasa też nie przejdzie) |
| `get_environment_data_type(env_type)` | Klasa parametrów dla typu; używa jej `load_training_config`, żeby zbudować parametry z sekcji `environment` pliku YAML |

### Dodanie nowego środowiska

1. Jeśli potrzebne są nowe parametry: dataclass dziedzicząca po `BaseEnvironmentData`
   (`frozen=True, kw_only=True`), z `__post_init__` wywołującym `super().__post_init__()`.
2. Klasa dziedzicząca po `BaseEnvironment[NowaKlasaParametrów]`: w `__init__` najpierw
   `super().__init__(params, client, seed)`, potem `self.ground = self.build_ground()`;
   implementacja `build_ground` i `get_ground_level`.
3. Nowa wartość w `EnvironmentType` i wpis w `_REGISTRY`.
4. Eksport w `environments/__init__.py`.

`load_training_config` obsłuży nowy typ bez zmian: klucze sekcji `environment` sprawdza względem
pól klasy parametrów.

## Przykład

```python
import pybullet as p
from neat_walking_robot.environments import EnvironmentType, SlopeEnvironmentData, create_environment
from neat_walking_robot.simulation import SimulationData, connect_and_configure_simulation

client = connect_and_configure_simulation(SimulationData(dt=1 / 480), p.GUI)
params = SlopeEnvironmentData(
    track_length=70.0, track_width=70.0, wall_height=9.0, wall_thickness=0.25,
    ground_thickness=0.2, friction=1.0, buffer_space=0.5,
    slope_range=20.0, incline=10,
)
env = create_environment(EnvironmentType.SLOPE, params, client, seed=1)
print(env.get_starting_pos(), env.get_ground_level(30.0, 0.0))   # dno 0.0, krawędź ok. 3.53 m
```

## Uwagi

- `buffer_space` ma trzy znaczenia: margines startu od ścian (klasa bazowa), promień płaskiego pola
  startowego (`RoughEnvironment`) i połowa boku dna krateru (`SlopeEnvironment`). W kraterze start
  musi więc spełniać jednocześnie |x₀| ≤ b i |x₀| ≤ L/2 − b.
- `get_ground_level` w `SlopeEnvironment` poza areną zwraca h (wysokość płaskiego terenu), a nie
  `-1.0` jak `RoughEnvironment`. Nic z tego nie korzysta.
- Wysokość korpusu w metrykach epizodu to odległość **pionowa** od podłoża. Na zboczu krateru
  odległość prostopadła jest mniejsza o czynnik cos α (przy 30° odczyt jest o 15,5% za duży);
  ma to znaczenie dla progów wysokości w funkcjach celu, zanim krater trafi do treningu.
- Promień `rayTest` puszczony dokładnie wzdłuż szwu dwóch prostopadłościanów krateru (np. y = b)
  może chybić oba i zwrócić brak trafienia; to artefakt pomiaru, nie dziura w podłożu.
- W `flatten_starting_space` gałąź `transition_distance == 0` (skok bez przejścia) jest
  nieosiągalna, bo walidacja wymaga `transition_distance > 0`.
- `get_ground_level` w `RoughEnvironment` zakłada teren w przedziale z ∈ (−5, 5) i zwraca `-1.0`,
  gdy promień trafi najpierw w coś innego niż podłoże (np. ścianę albo robota).
- Narożniki areny nie są wypełnione: ściany boczne i czołowe stykają się tylko krawędziami.
  Wnętrze areny jest zamknięte, więc nie wpływa to na trening.
- `max_slope_deg` liczy nachylenie z siatki wysokości (różnice skończone), czyli opisuje teren
  przy rozdzielczości `cell_size`.

Testy: `tests/environments/` (`test_common.py`, `test_factory.py`, `test_flat.py`, `test_params.py`,
`test_rough.py`, `test_slope.py`).
