# Wyniki przebiegów (`results/`, `figures/`, `logs/`)

Opis zawartości katalogów z danymi eksperymentów. Same wyniki i ich interpretacja są w pliku
[`Dokumentacja projektu neat-walking-robot.docx`](Dokumentacja%20projektu%20neat-walking-robot.docx),
rozdział „Dotychczasowe wyniki”.

## Układ katalogów

```
results/<seria>/<nazwa>_<ziarno>_<RRRR-MM-DD_GG-MM-SS>/   jeden przebieg treningu
figures/<seria>/                                         wykresy i podsumowania serii
logs/<nazwa>_<ziarno>.log                                wyjście przebiegów z kolejki (UTF-16)
```

Seria to jeden eksperyment; nazwa serii zawiera datę rozpoczęcia. Katalog `results/` jest śledzony
przez gita z wyjątkiem checkpointów (`.gitignore`: `/results/**/neat-checkpoint-*`); `figures/` jest
śledzony w całości.

## Katalog przebiegu

Tworzy go `scripts/train.py` ([scripts.md](scripts.md#trainpy)).

| Plik | Zawartość | Kto tworzy | Wymagany przez `load_run` |
|---|---|---|---|
| `<plik>.ini`, `<plik>.yaml` | Kopie konfiguracji NEAT i treningu | `train.py` | `.ini` tak |
| `training_config.pkl` | `TrainingConfig` (pickle) | `train.py` | tak |
| `training_config.json` | `TrainingConfig` w czytelnej postaci | `train.py` | nie |
| `run_data.json` | Seria, nazwa, pokolenia, procesy, populacja, czas [s], wersja `neat-python`, commit i flaga zmian, `restored_from` | `train.py` | tak |
| `fitness_history.csv` | Na pokolenie: najlepszy i średni fitness | `train.py` | tak |
| `speciation.csv` | Na pokolenie: rozmiary wszystkich gatunków (0 dla gatunków już wymarłych) | `train.py` | tak |
| `species_fitness.csv` | Na pokolenie: fitness gatunków | `train.py` | nie |
| `most_fit_genomes.pkl` | Lista najlepszych genomów kolejnych pokoleń | `train.py` | tak |
| `winner.pkl` | Najlepszy genom ostatniego pokolenia | `train.py` | nie (używa go `replay.py`) |
| `neat-checkpoint-N` | Checkpointy `neat-python` co 10 pokoleń; źródło dla `--restore` | `train.py` | nie; poza gitem |
| `best_metrics.csv` | Pamięć podręczna ponownej symulacji (`ReplayRecord` na pokolenie) | `plot_runs.py --replay` | nie |
| `validation_<kąt>deg_<trasy>paths.csv` | Walidacja na stałych trasach (`ValidationRecord` na pokolenie) | `validate.py` | nie |

## Serie w `results/` (stan 2026-12-13)

| Seria | Przebiegi | Opis |
|---|---|---|
| `diagnostics_toes_2026-12-10` | `FR_toe`, `FL_toe`, `RR_toe`, `RL_toe`, `FRONT_toes`, `REAR_toes`, `ALL_toes` × ziarna 1–3 | Seria diagnostyczna: sztywna podstawa, funkcja celu = droga stóp, 150 pokoleń |
| `pilot_flat_2026-12-11` | `GP_1`, `VR_1` | Pilot przed etapem 0: 20 pokoleń |
| `flat_stage_0_2026-12-11` | `flat_stage_GP` × 2, `flat_stage_VR` × 2, `flat_stage_VX` × 1 | Etap 0: płaski teren, z kierunkiem (GP) i bez (VR, VX), 300 pokoleń |
| `flat_stage_1_2026-12-12` | `GP_a30` × 2 (z checkpointu 300 `flat_stage_GP_1`), `GP_a30_scratch` × 2 (od zera, 600 pokoleń) | Etap 1: trasy ze skrętami do 30°, curriculum a nauka od zera |
| `flat_stage_2_2026-12-13` | `GP_a60_1` (z checkpointu 300 `GP_a30_2`) | Etap 2: skręty do 60°; w toku |

`GP_a30_scratch_2` był trenowany na laptopie i nie ma checkpointów w repozytorium. Przebiegi
wcześniejszych serii (2–9.12) są na gałęzi `archive/old_observation_vector`; ich pickle nie wczytają
się na `main` (33 wejścia, inne funkcje celu).

## Wykresy w `figures/`

| Katalog | Zawartość |
|---|---|
| `diagnostics_toes_2026-12-10/` | `best_fitness*` (pojedyncze stopy osobno: `*_single_toe`), `best_structure*`, `best_replay*`, `summary_all_toes.csv`, `summary_single_toe.csv` |
| `flat_stage_0_2026-12-11/` | `best_fitness`, `best_replay`, `best_structure`, `summary.csv` (GP i VR) |
| `flat_stage_1_2026-12-12/` | `best_fitness`, `best_fitness_shared`, `best_replay`, `best_structure`, `summary.csv` |
| `environments_2026-12-13/` | Widoki z góry trzech aren z robotem w punkcie startowym (`flat_*`, `rough_*`, `slope_*`; `*_full` cała arena, `*_close` zbliżenie); renderer `ER_TINY_RENDERER` |
| `fitness_series_2026-12-03/`, `neat_series_F1_2026-12-04/`, `height_penalty_2026-12-07/`, `radial_velocity_series/`, `pilot_series/` | Wykresy wcześniejszych serii (dane na gałęzi archiwalnej) |

Wykresy zapisywane są jako PDF (do pracy) i PNG; etykiety są po polsku.

## Uwagi

- Ponowna symulacja jest dokładna tylko na maszynie, która trenowała przebieg (determinizm w obrębie
  jednej maszyny i wersji PyBulleta); `fitness_mismatches` w `summary.csv` to sprawdza.
- `dirty: true` w `run_data.json` pojawia się także przy samych nieśledzonych katalogach przebiegów.
- `StatisticsReporter` na Windowsie zapisuje pusty wiersz po każdym wierszu CSV; `analysis.runs` je pomija.
