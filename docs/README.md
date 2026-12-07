# Dokumentacja projektu neat-walking-robot

Projekt inżynierski: algorytm neuroewolucyjny NEAT (biblioteka `neat-python` 2.0.0) uczy chodu
czworonożnego robota Unitree A1 w symulatorze PyBullet. Sieć neuronowa ewoluowana przez NEAT
dostaje w każdym kroku sterowania stan robota (33 liczby) i zwraca docelowe prędkości 12 stawów.

Dokumentacja opisuje stan kodu z 2026-12-05 (commit `053fa22` z niezacommitowanymi zmianami
w `analysis/`). Źródłem prawdy jest zawsze kod: jeśli dokument i kod się różnią, nieaktualny
jest dokument.

## Spis treści

| Dokument | Zakres | Stan |
|---|---|---|
| [neat_walking_robot/README.md](neat_walking_robot/README.md) | Przegląd pakietu: podpakiety, zależności, przepływ treningu i analizy, konwencje | gotowe |
| [neat_walking_robot/simulation.md](neat_walking_robot/simulation.md) | Konfiguracja świata fizycznego PyBullet | gotowe |
| [neat_walking_robot/environments.md](neat_walking_robot/environments.md) | Ogrodzone areny: płaska, nierówna (heightfield), rampa; klasa bazowa i fabryka | gotowe |
| [neat_walking_robot/robot.md](neat_walking_robot/robot.md) | Specyfikacja robota, klasa `Robot`, wektor obserwacji, sterowanie, narzędzia do stawów | gotowe |
| [neat_walking_robot/neat_setup.md](neat_walking_robot/neat_setup.md) | Wczytywanie konfiguracji NEAT z własnymi funkcjami aktywacji | gotowe |
| [neat_walking_robot/training.md](neat_walking_robot/training.md) | Konfiguracja treningu (YAML), epizod i metryki, funkcje celu, ocena genomów | gotowe |
| [neat_walking_robot/analysis.md](neat_walking_robot/analysis.md) | Wczytywanie przebiegów, struktura sieci, ponowna symulacja, wykresy | gotowe |
| skrypty (`scripts/`) | `train.py`, `replay.py`, `plot_runs.py`, `run_queue.ps1` | planowane |
| konfiguracje (`configs/`) | pliki NEAT `*.ini` i pliki treningu `*.yaml` | planowane |
| wyniki (`results/`, `figures/`) | zawartość katalogu przebiegu, nazewnictwo | planowane |
| testy (`tests/`) | co i jak jest testowane | planowane |
| eksperyment tarcia (`physics/`) | kalibracja tarcia na równi pochyłej | planowane |

## Szybki start

```
uv sync
uv run pytest
uv run python scripts/train.py --train_config tconfig_F1.yaml --neat_config a1_02.ini --seed 1 --workers 12 --name F1
uv run python scripts/replay.py --run_name <katalog_przebiegu_w_results>
uv run python scripts/plot_runs.py --runs "F1_*" --out <podkatalog_figures> --replay --workers 9
```

## Konwencje dokumentacji

- Tekst po polsku; nazwy z kodu (moduły, klasy, funkcje, pola, klucze YAML) w oryginalnym brzmieniu
  i w `takim formacie`.
- Jednostki SI: metry, sekundy, radiany, niutonometry. Wyjątek: nachylenie rampy (`incline`) w stopniach.
- Układ współrzędnych świata: oś z w górę, arena wyśrodkowana w punkcie (0, 0), robot startuje
  domyślnie w środku areny.
- Każdy dokument modułu kończy się sekcją „Uwagi”: znane ograniczenia, pułapki i miejsca,
  w których kod zachowuje się inaczej, niż sugeruje nazwa.
