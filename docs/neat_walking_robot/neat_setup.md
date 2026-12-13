# `neat_walking_robot.neat_setup`

Plik: `src/neat_walking_robot/neat_setup/setup.py`

Podpakiet wczytuje konfigurację NEAT z pliku `.ini` i rejestruje w niej własne funkcje aktywacji.
Nazwa `neat_setup` (a nie `neat`) zapobiega pomyleniu z biblioteką `neat-python`, importowaną jako `neat`.

## `load_neat_config(path) -> neat.Config`

1. Tworzy `neat.Config` ze standardowymi klasami `neat-python`: `DefaultGenome`, `DefaultReproduction`,
   `DefaultSpeciesSet`, `DefaultStagnation`.
2. Dla każdego wpisu w `_ACTIVATION_FUNCTIONS_REGISTRY` wywołuje
   `neat_config.genome_config.add_activation(nazwa, funkcja)`.

Używają jej `scripts/train.py`, `scripts/replay.py` i `analysis.runs.load_run`. Konfigurację NEAT
w projekcie zawsze wczytuje się tą funkcją, nie bezpośrednio przez `neat.Config`: genom przechowuje
tylko **nazwę** funkcji aktywacji, a zamiana nazwy na funkcję następuje dopiero przy budowie sieci
(`FeedForwardNetwork.create`). Konfiguracja bez rejestracji wczyta się bez błędu, ale budowa
pierwszej sieci zakończy się wyjątkiem o nieznanej funkcji aktywacji.

## `plain_tanh(x)`

Zwykły tangens hiperboliczny: `math.tanh(x)`.

Wbudowana w `neat-python` funkcja `tanh` liczy tanh(2,5 · z) (z obciętym do ±60), więc każda waga
i bias działa tam ze współczynnikiem 2,5. `plain_tanh` usuwa ten współczynnik. Sieć z wbudowanym
`tanh` i wagami w jest równoważna sieci z `plain_tanh` i wagami 2,5 · w, więc zmiana funkcji jest
w praktyce przeskalowaniem przestrzeni wag: przy tych samych ustawieniach mutacji (`*_mutate_power`,
`*_init_stdev`, `*_max_value`) zmiany zachowania sieci są 2,5 raza mniejsze.

Wyjścia z `plain_tanh` leżą w (−1, 1), czyli w zakresie, którego oczekuje `Robot.apply_action`.

## Rejestr funkcji aktywacji

```python
_ACTIVATION_FUNCTIONS_REGISTRY = {
    "plain_tanh": plain_tanh,
}
```

Dodanie funkcji:

1. Zwykła funkcja jednego argumentu zdefiniowana **na najwyższym poziomie modułu** (musi dać się
   zapiklować: `ParallelEvaluator` przy starcie procesów i checkpointy `neat-python`). `lambda`
   ani `functools.partial` się nie nadają.
2. Wpis w `_ACTIVATION_FUNCTIONS_REGISTRY`.
3. Nazwa w `activation_default` i/lub `activation_options` pliku `.ini`.

`add_activation` tylko dopisuje funkcję do słownika `activation_defs`; nie zmienia
`activation_default` ani `activation_options`. Nazwa istniejąca już w `neat-python` (np. `tanh`)
zostałaby nadpisana, dlatego własne funkcje mają własne nazwy.

## Pliki konfiguracyjne NEAT

Pliki `.ini` leżą w `configs/neat/`; ich warianty opisuje [configs.md](../configs.md). Wszystkie mają
m.in.:

```
num_inputs         = 32
num_outputs        = 12
feed_forward       = True
activation_default = plain_tanh
activation_options = plain_tanh
fitness_criterion  = max
no_fitness_termination = True
```

Wszystkie serie od 2026-12-10 używają `PD25_t18.ini` (populacja 200, `initial_connection =
partial_direct 0.25`, próg specjacji 1,8, `enabled_mutate_rate = 0`).

`neat-python` 2.0.0 odrzuca nieznane klucze konfiguracji, więc literówka w `.ini` kończy się błędem
już przy `load_neat_config`.

## Uwagi

- Testy modułu są pośrednie: `tests/training/test_evaluation.py` sprawdza, że konfiguracja używa
  `plain_tanh` i że jest to nieskalowany tanh; `tests/scripts/test_train.py` wczytuje zapisany
  przebieg przez `load_neat_config`.
- Nazwa pliku `setup.py` kojarzy się z plikiem instalacyjnym setuptools; w układzie `src` z `uv_build`
  nie powoduje to konfliktu.
