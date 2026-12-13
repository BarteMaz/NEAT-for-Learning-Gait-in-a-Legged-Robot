# Dokumentacja projektu neat-walking-robot

Algorytm neuroewolucyjny NEAT (biblioteka `neat-python` 2.0.0) uczy chodu
czworonożnego robota Unitree A1 w symulatorze PyBullet. Sieć neuronowa ewoluowana przez NEAT
dostaje w każdym kroku sterowania stan robota i kierunek do celu (32 liczby) i zwraca docelowe
prędkości 12 stawów.

Dokumentacja opisuje stan kodu z 2026-12-13 (commit `9fff089`, koniec etapu 1 i początek etapu 2).
Źródłem prawdy jest zawsze kod: jeśli dokument i kod się różnią, nieaktualny jest dokument.

Pełny opis projektu razem z wynikami eksperymentów (seria diagnostyczna, etap 0 i etap 1),
wykresami i bibliografią jest w pliku Word
[`Dokumentacja projektu neat-walking-robot.docx`](Dokumentacja%20projektu%20neat-walking-robot.docx).
Dokumenty Markdown poniżej są referencją kodu: opisują moduły, pliki i ich kontrakty.

## Spis treści

| Dokument | Zakres |
|---|---|
| [neat_walking_robot/README.md](neat_walking_robot/README.md) | Przegląd pakietu: podpakiety, zależności, przepływ treningu i analizy, konwencje |
| [neat_walking_robot/simulation.md](neat_walking_robot/simulation.md) | Konfiguracja świata fizycznego PyBullet |
| [neat_walking_robot/environments.md](neat_walking_robot/environments.md) | Ogrodzone areny: płaska, nierówna (heightfield), krater; klasa bazowa i fabryka |
| [neat_walking_robot/robot.md](neat_walking_robot/robot.md) | Specyfikacja robota, klasa `Robot`, limity stawów, wektor obserwacji, sterowanie |
| [neat_walking_robot/neat_setup.md](neat_walking_robot/neat_setup.md) | Wczytywanie konfiguracji NEAT z własnymi funkcjami aktywacji |
| [neat_walking_robot/training.md](neat_walking_robot/training.md) | Konfiguracja treningu (YAML), zadanie z celem, epizod i metryki, funkcje celu, ocena genomów |
| [neat_walking_robot/analysis.md](neat_walking_robot/analysis.md) | Wczytywanie przebiegów, struktura sieci, ponowna symulacja, walidacja na stałych trasach, wykresy |
| [scripts.md](scripts.md) | `train.py`, `replay.py`, `validate.py`, `plot_runs.py`, `run_queue.ps1` |
| [configs.md](configs.md) | Pliki NEAT `*.ini` i pliki treningu `*.yaml` |
| [results.md](results.md) | Serie i katalogi przebiegów w `results/`, wykresy w `figures/`, logi |
| [tests.md](tests.md) | Co i jak jest testowane |
| [physics.md](physics.md) | Eksperyment kalibracji tarcia na równi pochyłej |

## Szybki start

```
uv sync
uv run pytest
uv run python scripts/train.py --train_config tconfig_goal_a30.yaml --neat_config PD25_t18.ini \
    --seed 1 --generations 300 --workers 12 --name GP_a30 --series flat_stage_1_2026-12-12 \
    --restore flat_stage_0_2026-12-11/flat_stage_GP_1_2026-12-11_14-06-02/neat-checkpoint-300
uv run python scripts/replay.py --series <seria> --run_name <katalog_przebiegu> [--generation N]
uv run python scripts/validate.py --series <seria> --run_name <katalog_przebiegu> --paths 40 --workers 12
uv run python scripts/plot_runs.py --series <seria> --runs "GP_a30_*" --out <podkatalog_figures> --replay --workers 9
```

## Konwencje dokumentacji

- Tekst po polsku; nazwy z kodu (moduły, klasy, funkcje, pola, klucze YAML) w oryginalnym brzmieniu
  i w `takim formacie`.
- Jednostki SI: metry, sekundy, radiany, niutonometry. Wyjątki: nachylenie krateru (`incline`) w stopniach,
  kąt tras w `validate.py --max_turn_angle` w stopniach.
- Układ współrzędnych świata: oś z w górę, arena wyśrodkowana w punkcie (0, 0), robot startuje
  domyślnie w środku areny, przodem w kierunku +x.
- Każdy dokument modułu kończy się sekcją „Uwagi”: znane ograniczenia, pułapki i miejsca,
  w których kod zachowuje się inaczej, niż sugeruje nazwa.
