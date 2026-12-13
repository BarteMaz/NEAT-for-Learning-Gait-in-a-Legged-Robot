# Testy (`tests/`)

Uruchomienie: `uv run pytest` (z katalogu głównego repozytorium). Testy uruchamiają prawdziwą
symulację PyBullet w trybie `DIRECT`, więc pełny zestaw trwa kilka minut.

Zestaw ma 375 funkcji testowych, a po rozwinięciu parametryzacji ok. 640 przypadków (2026-12-12:
629 przechodzi, 13 pominiętych). Pominięte to sprawdzenia terenu nierównego wykonywane dla każdego
pliku YAML, które dla plików z areną płaską nie mają czego sprawdzać.

## Struktura

| Plik | Funkcji | Co sprawdza |
|---|---|---|
| `conftest.py` | – | Wspólne fixtury: serwer `DIRECT` (`client`, `two_clients`), parametry środowisk (w tym `SLOPE_PARAMS`) |
| `simulation/test_simulation.py` | 10 | Walidacja `SimulationData`, swobodny spadek zgodny z grawitacją i krokiem czasu, konfiguracja tylko wskazanego serwera |
| `environments/test_common.py` | 12 | Wspólny kontrakt środowisk: budowa tylko we własnym serwerze, tarcie podłoża, położenie i wysokość ścian, punkt startu, identyczny świat przy tym samym ziarnie |
| `environments/test_params.py` | 11 | Walidacja `BaseEnvironmentData` |
| `environments/test_factory.py` | 7 | Rejestr, `create_environment`, odrzucenie złej klasy parametrów |
| `environments/test_flat.py` | 4 | Powierzchnia na z = 0, grubość i zasięg podłoża, klocek spoczywający na podłożu |
| `environments/test_rough.py` | 13 | Rozmiar siatki, amplituda, wypłaszczenie startu bez stopnia, ziarno, `get_ground_level` (promień, klocek na zgłoszonej wysokości), `max_slope_deg` |
| `environments/test_slope.py` | 21 | Krater: walidacja każdego warunku, dno i krawędź, kwadratowe poziomice, promienie z góry na siatce całej areny (bez dziur), kąty zboczy, symetria |
| `robot/test_robot.py` | 38 | Wczytanie i nazwy, limity stawów (w tym limit uda 102,5°), tarcie i tłumienie, reset i jego powtarzalność, skalowanie akcji i obserwacji, kontakty i położenia stóp, własny serwer |
| `robot/test_joints.py` | 9 | `JointInfo`, inspekcja modelu A1 |
| `training/test_config.py` | 44 | Wczytywanie YAML, błędne sekcje i klucze, `episode.goal`, GP bez celu, wszystkie pliki `configs/train/*.yaml` |
| `training/test_goals.py` | 11 | `GoalParams`, cele przed robotem i od poprzedniego celu, skręty w ±α, cele w obszarze, najmniejszy skręt przy ścianie, determinizm ziarna, obserwacja w układzie korpusu, postęp i zaliczenie, `NoGoal` |
| `training/test_episode.py` | 56 | Pętla epizodu: wywołania polityki, dystans, drogi stóp, podparcie i postawienia (filtr), powody końca i ich kolejność, kontakt korpusu, wysokość, prędkość do przodu i radialna, zadanie z celem, determinizm |
| `training/test_fitness.py` | 43 | Każda funkcja celu, współczynnik postawy, premia za cel, rejestry |
| `training/test_evaluation.py` | 13 | Zgodność `.ini` z robotem, `plain_tanh`, różnice plików serii NEAT, `init_worker`, `eval_genome` (determinizm, ziarno przebiegu jako ziarno celów) |
| `analysis/test_runs_and_plots.py` | 32 | Wczytywanie przebiegów, grupowanie, powtórka i zgodność fitnessu, pamięć podręczna, wykresy, podsumowanie |
| `analysis/test_structure.py` | 12 | Miary struktury na ręcznie zbudowanych genomach |
| `analysis/test_validation.py` | 7 | `episode_goal_seed`, powtórka z celami każdego pokolenia, walidacja (te same trasy, niezależność od liczby procesów, zmiana kąta), wybór kandydata, skrypt `validate.py` |
| `scripts/test_train.py` | 25 | Krótki przebieg `train.py`: katalog i jego zawartość, kopie konfiguracji, statystyki, identyczność oceny szeregowej i równoległej, start z checkpointu (`restore_population`) |
| `scripts/test_replay.py` | 7 | `choose_genome`, znaczniki celów, kamera za korpusem i klawisz F |

## Zasady

- Testy sprawdzają uzgodniony kontrakt modułu; nieudany test to zgłoszenie błędu w kodzie.
- Jeden test na wymóg; przypadki zebrane w pętlach zamiast osobnych parametryzacji, bez testów
  kosmetyki (decyzja z 2026-12-10).
- Skuteczność testów jest sprawdzana mutacyjnie: do kodu wprowadza się znane błędy (np. funkcja
  stopy wskazująca sumę czterech stóp, zły kierunek obrotu zbocza krateru, brak górnego `clip`)
  i sprawdza, czy testy je wykrywają. Przy testach mutacyjnych w pętli trzeba wyłączyć bytecode
  (`PYTHONDONTWRITEBYTECODE=1`), bo nieaktualny `.pyc` może przypisać wykrycie innej mutacji.
- Podpakiet `neat_setup` jest sprawdzany pośrednio w `test_evaluation.py` i `test_train.py`;
  skrypt `plot_runs.py` nie ma własnych testów (testowane są moduły, których używa), a `validate.py` ma jeden test w `analysis/test_validation.py`.
