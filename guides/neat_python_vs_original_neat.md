# neat-python 2.0.0 a oryginalny NEAT (Stanley & Miikkulainen 2002): różnice

Dokument zestawia różnice między biblioteką neat-python, której używamy (wersja **2.0.0**, zgodnie z `uv.lock`), a algorytmem NEAT opisanym w artykułach Stanleya i Miikkulainena z 2002 r. Podstawą są: dokumentacja https://neat-python.readthedocs.io/en/latest/, kod źródłowy neat-python 2.0.0 z PyPI, kod gałęzi `master` z GitHuba (wersja 2.1.0, niewydana) oraz dwa artykuły: „Evolving Neural Networks through Augmenting Topologies” (Evolutionary Computation 10(2), 2002; dalej **EC02**) i „Efficient Evolution of Neural Network Topologies” (CEC 2002, w plikach projektu; dalej **CEC02**).

Część wniosków sprawdziłem krótkimi testami na zainstalowanym neat-python 2.0.0; zaznaczam to przy danym punkcie.

## 0. Najważniejsza uwaga: dokumentacja „latest” opisuje inną wersję niż nasza

- Strona https://neat-python.readthedocs.io/en/latest/ jest budowana z gałęzi `master`, która w `pyproject.toml` ma wersję **2.1.0**. Na PyPI najnowsza wersja to **2.0.0** (wydana 2.03.2026); 2.1.0 nie została wydana. Tytuł dokumentacji mówi „1.1.0”, a blok cytowania „2.0.1”, więc numeracja w samej dokumentacji jest niespójna.
- Wszystkie opcje „zgodności z artykułem” opisane na stronie *NEAT-Python for Academic Research* i w *Configuration file description* z dopiskiem „Added in 2.1” **nie istnieją w 2.0.0**: `fitness_sharing`, `spawn_method`, `interspecies_crossover_prob`, `target_num_species`, `threshold_adjust_rate`, `threshold_min`, `threshold_max`, `compatibility_excess_coefficient`, `compatibility_include_node_genes`, `compatibility_enable_penalty`, `disable_rule`. neat-python 2.0.0 odrzuca nieznane klucze konfiguracji (`UnknownConfigItemError`), więc wpisanie ich do `a1.ini` zakończy się błędem.
- Kilka zmian zachowania, które dokumentacja „latest” przedstawia jako obecny stan, w 2.0.0 działa inaczej (odległość liczona po kluczach, reguła 75%, deduplikacja podziału połączenia). Opisuję je niżej przy odpowiednich punktach.

Wniosek dla pracy: opis implementacji w pracy trzeba opierać na kodzie 2.0.0, a nie na dokumentacji „latest”.

## 1. Reprezentacja genomu i neuronu

| | oryginalny NEAT | neat-python 2.0.0 |
|---|---|---|
| Bias | osobny węzeł biasu (wejście o stałej wartości 1,0), który może się łączyć z każdym węzłem poza wejściami; jego wpływ to zwykła waga połączenia (EC02) | **atrybut każdego węzła** (`bias`), mutowany jak waga (`bias_mutate_*`, `bias_replace_rate`, ograniczenie do `[bias_min_value, bias_max_value]`) |
| Wzór neuronu | `σ(Σ wᵢxᵢ)` | `activation(bias + response · aggregation(wᵢxᵢ))` |
| `response` | brak | mnożnik sumy, ewoluowany atrybut węzła (u nas zablokowany: `response_mutate_rate = 0`, `response_init_stdev = 0`) |
| Funkcja aktywacji | jedna: zmodyfikowana sigmoida `1/(1+e^(−4,9x))` (EC02) | wybierana z `activation_options`, może mutować (`activation_mutate_rate`); wbudowana `sigmoid` to `1/(1+e^(−5x))`, a wbudowana **`tanh` to `tanh(2,5x)`** (kod `activations.py`) |
| Agregacja | suma | wybierana z `aggregation_options` (`sum`, `product`, `min`, `max`, `mean`, `median`, `maxabs`), może mutować |
| Geny węzłów | tylko typ (wejście, ukryty, wyjście, bias) | pełnoprawne geny z atrybutami, które dziedziczy się przy krzyżowaniu i które wchodzą do odległości genetycznej |
| Stałe czasowe (CTRNN) | brak | atrybut `time_constant` (od 2.0), używany tylko przez sieci CTRNN |

**Znaczenie dla nas:** używamy `tanh`, więc każda waga i bias działa ze współczynnikiem 2,5. `weight_mutate_power = 0.2` odpowiada perturbacji ok. 0,5 w jednostkach „zwykłego” `tanh`, a nasycenie neuronu zaczyna się już przy |suma| ≈ 1.

## 2. Populacja początkowa

| | oryginalny NEAT | neat-python 2.0.0 |
|---|---|---|
| Topologia | jednolita populacja bez neuronów ukrytych, **każde wejście połączone bezpośrednio z każdym wyjściem**, losowe wagi (EC02: „uniform population of networks with zero hidden nodes”) | opcja `initial_connection`; **domyślnie `unconnected`** (zero połączeń). Inne: `fs_neat_nohidden`, `fs_neat_hidden`, `full_direct`, `full_nodirect`, `partial_direct p`, `partial_nodirect p` |
| Neurony ukryte na starcie | brak | można dodać (`num_hidden`) |

Uwagi:
- Strona *Academic Research* podaje `initial_connection = unconnected` jako ustawienie „kanoniczne”. To nie zgadza się z artykułem: oryginał zaczyna od pełnego połączenia wejście-wyjście, czyli od odpowiednika `full_direct` przy `num_hidden = 0`. `unconnected` jest jeszcze bardziej minimalne niż oryginał.
- **Nasz start `full_direct` jest więc zgodny z oryginałem.** Uwaga do `neat_config_analysis.md`, punkt 3: zdanie „w oryginalnym NEAT start jest minimalny (kilka genów)” jest nieścisłe. Oryginał przy 33 wejściach i 12 wyjściach też zacząłby od 396 genów. Problem zapadki wyłączania wynika z liczby genów od startu i z reguły 75% (punkt 8), a nie z odejścia od oryginału w sposobie startu.
- Wada 2.0.0 (sprawdzona testem): przy `num_hidden > 0` każdy genom dostaje neurony ukryte o **innych identyfikatorach** (genom 1: węzeł 1, genom 2: węzeł 2, …), bo identyfikatory pochodzą z jednego globalnego licznika. Początkowe neurony ukryte różnych genomów nie są więc homologiczne, a ich połączenia mają różne numery innowacji. U nas `num_hidden = 0`, więc nas to nie dotyczy.

## 3. Numery innowacji

| | oryginalny NEAT | neat-python 2.0.0 |
|---|---|---|
| Co dostaje numer | każdy nowy gen połączenia | każdy gen połączenia (`DefaultConnectionGene.innovation`, od wersji 1.0) |
| Deduplikacja | lista innowacji z bieżącego pokolenia: identyczna mutacja w tym samym pokoleniu dostaje ten sam numer (EC02) | słownik `(wejście, wyjście, typ_mutacji)` czyszczony na początku każdego pokolenia (`InnovationTracker.reset_generation`); typy: `initial_connection`, `add_connection`, `add_node_in`, `add_node_out` |
| Podział tego samego połączenia przez kilka genomów w jednym pokoleniu | ten sam nowy węzeł i te same dwa numery innowacji | **różne węzły i różne numery** (patrz niżej) |
| Identyfikatory węzłów | wynikają z historii innowacji | globalny licznik `node_indexer`, każdy `add_node` dostaje nowy identyfikator |

**Błąd deduplikacji w 2.0.0 (sprawdzony testem):** `mutate_add_node` najpierw przydziela nowy identyfikator węzła z globalnego licznika, a potem pyta tracker o innowację dla klucza `(i, nowy_węzeł, 'add_node_in')`. Nowy węzeł jest za każdym razem inny, więc klucz nigdy się nie powtarza i deduplikacja dla podziału połączenia **nigdy nie działa**. W teście dwa genomy podzieliły w tym samym pokoleniu to samo połączenie (−1, 0) i dostały węzły 21 i 22 oraz innowacje 63/64 i 65/66. Komentarz w kodzie 2.0.0 i strona *Innovation Numbers* („Fully paper-compliant”) mówią coś innego. Gałąź `master` (2.1) naprawia to metodą `InnovationTracker.get_node_split`.

Inne szczegóły:
- Ponieważ typ mutacji jest częścią klucza, to samo połączenie `i → o` może mieć różne numery innowacji: inny, jeśli powstało na starcie (`initial_connection`), a inny, jeśli zostało usunięte i dodane ponownie (`add_connection`) w późniejszym pokoleniu. W oryginale też deduplikacja dotyczy tylko jednego pokolenia, więc ponowne dodanie w innym pokoleniu również dałoby nowy numer.
- Skutek dla nas: neurony ukryte dodane niezależnie w dwóch liniach ewolucyjnych nigdy nie są homologiczne. Krzyżowanie nie może połączyć dwóch rozwiązań, które niezależnie „wymyśliły” ten sam neuron, a każdy taki neuron zwiększa odległość genetyczną o pełne geny rozłączne.

## 4. Odległość genetyczna (kompatybilność)

Oryginał (EC02, CEC02):

  δ = c₁·E/N + c₂·D/N + c₃·W̄

- E: geny nadmiarowe (excess), D: rozłączne (disjoint), rozróżniane po zakresie numerów innowacji;
- W̄: **średnia** różnica wag genów pasujących;
- N: liczba genów w większym genomie; EC02 dopuszcza N = 1, gdy oba genomy mają mniej niż 20 genów;
- tylko geny połączeń, bez węzłów;
- parametry z EC02: c₁ = c₂ = 1,0, c₃ = 0,4, δₜ = 3,0 (w zadaniu DPNV: c₃ = 3,0, δₜ = 4,0).

neat-python 2.0.0 (`DefaultGenome.distance`, `genes.py`):

  δ = δ_węzły + δ_połączenia

  δ_połączenia = [ c_d·(D + E) + c_w·Σ_pasujące (|w₁ − w₂| + 1·[enabled₁ ≠ enabled₂]) ] / N_połączeń

  δ_węzły = [ c_d·D_węzłów + c_w·Σ_pasujące (|Δbias| + |Δresponse| + |Δtime_constant| + [inna aktywacja] + [inna agregacja]) ] / N_węzłów

Różnice:
1. **Geny dopasowuje się po kluczu `(wejście, wyjście)`, a nie po numerze innowacji.** Krzyżowanie w 2.0.0 używa numerów innowacji, więc oba mechanizmy mogą uznać tę samą parę genów raz za pasującą, a raz za rozłączną (np. połączenie dodane ponownie z nowym numerem). Gałąź `master` (2.1) zmienia odległość na dopasowanie po innowacji. Strona *Academic Research* opisuje już stan z 2.1.
2. **Excess i disjoint mają ten sam współczynnik** (`compatibility_disjoint_coefficient`), czyli c₁ = c₂. W oryginalnych eksperymentach też c₁ = c₂ = 1, więc praktycznie bez znaczenia.
3. **Człon wag to suma podzielona przez N, a nie średnia.** Wychodzi c₃·(M/N)·W̄, gdzie M to liczba genów pasujących. Gdy genomy mają podobny zestaw genów (u nas M ≈ N ≈ 400), wynik jest prawie taki sam jak w oryginale.
4. **Kara za różny stan `enabled`** (+1·c_w na gen); w oryginale jej nie ma.
5. **Człon węzłowy** dodawany do odległości; w oryginale go nie ma.
6. **Brak reguły N = 1 dla małych genomów.**

**Znaczenie dla nas:** mała odległość w naszych populacjach (mediana ok. 1,4 w `neat_config_analysis.md`) nie jest wyłącznie artefaktem neat-python. Przy ok. 400 genach pasujących również oryginalny wzór daje głównie c₃·W̄, czyli średnią różnicę wag. Specyfika neat-python to człon węzłowy i kara za `enabled`, które przy powszechnym wyłączaniu genów mogą stanowić znaczną część odległości.

## 5. Specjacja

| | oryginalny NEAT | neat-python 2.0.0 (`DefaultSpeciesSet.speciate`) |
|---|---|---|
| Reprezentant gatunku | **losowy** członek gatunku z poprzedniego pokolenia (EC02) | genom z **nowej** populacji najbliższy staremu reprezentantowi; staje się członkiem i nowym reprezentantem **bez sprawdzania progu** |
| Przydział genomu | **pierwszy** gatunek, dla którego δ < δₜ (first-fit) | gatunek o **najbliższym** reprezentancie spośród tych z δ < δₜ (best-fit) |
| Kolejność | dowolna | deterministyczna: rosnące identyfikatory genomów |
| Znikanie gatunków | gatunek, do którego nikt nie trafił, znika | każdy istniejący gatunek zawsze dostaje co najmniej reprezentanta, więc gatunek **znika tylko przez stagnację** |
| Próg | stały δₜ; w późniejszych pracach i w implementacji C++ także dynamiczny | stały `compatibility_threshold`; dynamiczny dopiero w 2.1 (`target_num_species`) |

## 6. Funkcja celu i współdzielenie dopasowania (fitness sharing)

### Interfejs funkcji celu

- Oryginał: funkcja celu jest częścią opisu zadania i jest **dodatnia** (np. XOR: `(4 − Σ|błąd|)²`; DPNV: funkcja Gruau i in. z karą za oscylacje). Dodatniość jest potrzebna, bo dopasowanie dzieli się przez liczebność gatunku i przydziela potomstwo proporcjonalnie.
- neat-python 2.0.0: użytkownik podaje `eval_genomes(genomes, config)` (albo funkcję dla jednego genomu w `ParallelEvaluator`) i musi przypisać `genome.fitness` każdemu genomowi; brak przypisania kończy się wyjątkiem. Większe = lepsze. **Wartości ujemne są dozwolone**, bo dopasowanie jest normalizowane (niżej). Biblioteka nie dzieli fitness przez liczebność gatunku na poziomie osobnika; `genome.fitness` zostaje „surowe”.
- Elita (`elitism`) jest oceniana ponownie w każdym pokoleniu, bo należy do nowej populacji. Przy ocenie deterministycznej (u nas) nie ma to znaczenia.

### Dopasowanie skorygowane i przydział potomstwa

Oryginał (EC02, CEC02):
- f′ᵢ = fᵢ / Σⱼ sh(δ(i, j)), gdzie sh = 1 dla δ < δₜ, czyli w praktyce fᵢ / liczebność gatunku;
- gatunek dostaje potomstwo proporcjonalne do **sumy** f′ᵢ swoich członków, co jest równe **średniemu surowemu dopasowaniu gatunku**: N′ⱼ = Σᵢ f′ᵢⱼ / f̄′.

neat-python 2.0.0 (`DefaultReproduction.reproduce`):
1. Bierze tylko gatunki, które nie zostały usunięte przez stagnację.
2. Dla każdego gatunku: `af = (średnia_fitness_gatunku − min_fitness) / max(1.0, max_fitness − min_fitness)`, gdzie min i max liczy się po wszystkich osobnikach tych gatunków.
3. `compute_spawn`: cel = `af / Σaf · pop_size` (co najmniej `min_species_size`), ale nowa liczebność przesuwa się tylko **o połowę drogi** od poprzedniej liczebności do celu (wygładzanie); potem normalizacja do `pop_size` i dokładne wyrównanie (`_adjust_spawn_exact`: nadwyżkę zabiera się największym gatunkom, brak dokłada najmniejszym).
4. Efektywne minimum liczebności to `max(min_species_size, elitism)`.

Różnice w praktyce:
- **Przesunięcie o minimum.** Gatunek ze średnią równą najgorszemu osobnikowi w populacji dostaje af = 0, czyli tylko minimalną liczebność. Proporcje zmieniają się względem oryginału: np. średnie 1,0 i 1,2 przy min = 0,9 dają w oryginale stosunek 1 : 1,2, a w neat-python 0,1 : 0,3, czyli 1 : 3. Selekcja między gatunkami jest więc **silniejsza** niż w oryginale; dokumentacja („latest”) nazywa to presją „rangową” i ostrzega, że przy małej wariancji może eliminować gatunki bliskie optimum.
- **Niezmienniczość.** Wynik nie zależy od dodania stałej do funkcji celu (oryginał zależy). Od skalowania nie zależy tylko wtedy, gdy rozstęp fitness w populacji jest ≥ 1; przy rozstępie < 1 dzielnik to 1, więc skala funkcji celu wpływa na podział potomstwa.
- **Wygładzanie** sprawia, że liczebność gatunku reaguje na zmianę dopasowania z opóźnieniem (połowa różnicy na pokolenie); w oryginale liczebność ustawia się od razu.
- W 2.1 (niewydana): `fitness_sharing = canonical` (średnia bez normalizacji, z przesunięciem w górę tylko przy ujemnych średnich) i `spawn_method = proportional`.

**Znaczenie dla nas:** nasz fitness bywa ujemny (upadek, kara). W neat-python to działa poprawnie, ale w oryginalnym schemacie wymagałoby przesunięcia funkcji celu do wartości dodatnich. Przy jednym gatunku (stan z przebiegów z 21-25.11) cały ten mechanizm nie ma znaczenia.

## 7. Stagnacja, elitaryzm i selekcja rodziców

| | oryginalny NEAT | neat-python 2.0.0 |
|---|---|---|
| Stagnacja gatunku | gatunek, którego **maksymalne** dopasowanie nie wzrosło przez 15 pokoleń, nie rozmnaża się (EC02) | `species_fitness_func` (domyślnie **`mean`**; u nas `max`) porównywane z maksimum historii gatunku; po `max_stagnation` pokoleniach (domyślnie 15; u nas 20) gatunek jest **usuwany w całości** |
| Ochrona najlepszych gatunków | brak takiego parametru | `species_elitism` (u nas 2): tylu najlepszych gatunków stagnacja nie usuwa |
| Stagnacja całej populacji | gdy dopasowanie populacji nie rośnie przez ponad 20 pokoleń, rozmnażają się **tylko dwa najlepsze gatunki** (CEC02, EC02) | **brak** |
| Wymarcie | — | gdy wszystkie gatunki wymrą: `CompleteExtinctionException` albo nowa losowa populacja (`reset_on_extinction`) |
| Elitaryzm | mistrz każdego gatunku **liczącego więcej niż 5 osobników** kopiowany bez zmian (EC02) | `elitism` najlepszych z **każdego** gatunku, niezależnie od jego wielkości |
| Kto się rozmnaża | najlepsza część gatunku (CEC02: 60% w zadaniu DPNV) | `survival_threshold` (domyślnie 0,2), co najmniej 2 osobniki; elita też należy do puli rodziców |
| Wybór pary | losowe kojarzenie w obrębie najlepszych | dwóch rodziców losowanych **jednostajnie ze zwracaniem** z puli; nie ma selekcji proporcjonalnej ani turniejowej wewnątrz puli |

## 8. Krzyżowanie

| | oryginalny NEAT | neat-python 2.0.0 (`configure_crossover`, `BaseGene.crossover`) |
|---|---|---|
| Wyrównanie genów | po numerach innowacji | po numerach innowacji (od 1.0) |
| Geny pasujące | losowo od jednego z rodziców | **każdy atrybut osobno** losowany od jednego z rodziców (waga od jednego, `enabled` od drugiego) |
| Geny excess/disjoint | od lepszego rodzica; **przy równym dopasowaniu od obu losowo** (EC02, CEC02) | zawsze tylko od „lepszego” rodzica; przy remisie lepszym jest **drugi** z wylosowanych (`genome2`), geny pierwszego są tracone |
| Geny węzłów | wynikają z połączeń | wszystkie węzły lepszego rodzica; węzły wspólne krzyżowane atrybut po atrybucie; węzły tylko słabszego rodzica pomijane |
| Sieć jednokierunkowa | — | przy `feed_forward = True` gen, który zamknąłby cykl, jest pomijany |
| Reguła 75% | „75% szans, że dziedziczony gen jest wyłączony, jeśli był wyłączony u któregokolwiek rodzica” (EC02) | stan `enabled` najpierw dziedziczony losowo, potem, jeśli którykolwiek rodzic ma gen wyłączony, wymuszenie wyłączenia z p = 0,75. Efekt: **87,5% wyłączonych**, gdy wyłączony jest u jednego rodzica, i **100%**, gdy u obu |
| Krzyżowanie międzygatunkowe | 0,001 (EC02) | **brak** (w 2.1: `interspecies_crossover_prob`) |
| Udział potomstwa bez krzyżowania | 25% potomstwa tylko z mutacji (EC02) | brak osobnego parametru; „klon” powstaje, gdy dwa razy wylosuje się tego samego rodzica (prawdopodobieństwo 1/k przy puli k rodziców, u nas np. 1/20 = 5%) |
| Potomstwo bez mutacji | możliwe | **każdy** potomek przechodzi mutację |

Reguła 75% w 2.0.0 odpowiada implementacji referencyjnej Stanleya w C++ (tak opisuje ją kod gałęzi `master`, gdzie to zachowanie nazywa się `disable_rule = stanley`). W 2.1 domyślne zachowanie zmieniono na dosłowne 75%, a CHANGELOG nazywa to poprawką. Dla nas to ważne: zapadka wyłączania genów opisana w `neat_config_analysis.md` (punkt 3) jest w 2.0.0 silniejsza niż wynikałoby z tekstu artykułu.

## 9. Mutacje wag i atrybutów

| | oryginalny NEAT | neat-python 2.0.0 (`FloatAttribute.mutate_value`) |
|---|---|---|
| Decyzja | 80% szans, że **genom** ma mutowane wagi; wtedy **każda** waga: 90% perturbacja, 10% nowa losowa wartość (EC02) | dla **każdego genu osobno**: z p = `weight_mutate_rate` perturbacja, z p = `weight_replace_rate` nowa wartość, w pozostałych przypadkach bez zmian; nie ma decyzji na poziomie genomu |
| Rozkład perturbacji | jednostajny (EC02: „uniformly perturbed”) | **normalny** N(0, `weight_mutate_power`) |
| Nowa wartość | losowa | z rozkładu początkowego (`weight_init_*`: normalny albo jednostajny) |
| Ograniczenie wartości | nieopisane w artykule | obcięcie do `[weight_min_value, weight_max_value]` |
| Geny wyłączone | — | mutowane tak samo jak włączone |
| Bias, response, aktywacja, agregacja | — | mutowane analogicznie (własne parametry); aktywacja i agregacja przez losowy wybór z listy opcji |
| Mutacja `enabled` | brak w artykule | `enabled_mutate_rate`: z tym p gen dostaje **losową** wartość (50/50), więc faktyczna zmiana stanu zachodzi z p/2; `enabled_rate_to_true_add` / `enabled_rate_to_false_add` pozwalają przesunąć ją w jedną stronę |

## 10. Mutacje strukturalne

| | oryginalny NEAT | neat-python 2.0.0 |
|---|---|---|
| Kierunek | tylko **dodawanie** (komplikowanie, „complexification”) | dodawanie **i usuwanie**: `node_delete_prob`, `conn_delete_prob` |
| Prawdopodobieństwa (EC02) | dodanie węzła 0,03, dodanie połączenia 0,05 (0,3 przy dużej populacji) | dowolne; w przykładach 0,2 / 0,5 |
| Kilka mutacji naraz | — | przy `single_structural_mutation = false` każda z czterech mutacji losowana niezależnie, więc w jednym potomku może zajść kilka |
| Dodanie węzła | dzieli istniejące połączenie: stare wyłączone, wejście nowego węzła z wagą 1, wyjście z wagą starego połączenia | to samo; dodatkowo nowy węzeł dostaje **bias = 0** (od 1.1), aktywację `activation_default`; połączenie do podziału losowane spośród **wszystkich, także wyłączonych** |
| Dodanie połączenia | między dwoma niepołączonymi węzłami, z losową wagą; połączenia rekurencyjne dozwolone | **jedna próba** losowania pary; jeśli połączenie istnieje, nic się nie dzieje (albo zostaje włączone przy `structural_mutation_surer = true`); źródłem nie może być neuron wyjściowy; przy `feed_forward = True` odrzuca się połączenia tworzące cykl; waga z rozkładu początkowego |
| Usuwanie węzła | — | usuwa losowy neuron ukryty z jego połączeniami; w 2.0.0 mogą zostać „wiszące” neurony (2.1 je czyści) |

## 11. Sieć (fenotyp)

- `FeedForwardNetwork` liczy węzły warstwami i pomija węzły, które nie prowadzą do wyjść. Wyjście bez wejść daje stałą `activation(bias)`.
- `RecurrentNetwork` wykonuje jeden synchroniczny krok na wywołanie `activate()` (dwa bufory), więc każde połączenie ma opóźnienie o jeden krok, a sygnał przechodzi przez głęboką sieć w kilku wywołaniach. W implementacji referencyjnej C++ sieć jest aktywowana wielokrotnie, aż sygnał dotrze do wyjść (to szczegół implementacji, a nie artykułu).
- Dodatkowo: CTRNN (w 2.0.0 całkowanie metodą Eulera; w 2.1 metoda wykładnicza ETD1) i sieci impulsowe Izhikevicha. Żadnej z nich nie ma w artykule.
- Używamy `feed_forward = True`, więc dotyczy nas tylko pierwszy punkt.

## 12. Zakończenie ewolucji i inne funkcje biblioteki

- `fitness_criterion` (`max`, `min`, `mean`) i `fitness_threshold` decydują o zakończeniu, `no_fitness_termination` je wyłącza. W 2.0.0 `fitness_criterion = min` **działa tylko przy warunku zakończenia**; selekcja, elitaryzm, stagnacja i „najlepszy genom” zawsze zakładają, że większe = lepsze (naprawione w 2.1).
- `best_genome` to najlepszy genom ze wszystkich pokoleń, a nie z ostatniego.
- Funkcje bez odpowiednika w algorytmie: `seed` (powtarzalność), `ParallelEvaluator`, checkpointy (w 2.0.0 zapisywane po reprodukcji, więc po wznowieniu ostatnie pokolenie ocenia się ponownie), reportery, eksport sieci.

## 13. Niespójności w dokumentacji

1. Numer wersji (tytuł 1.1.0, cytowanie 2.0.1, opisywany kod 2.1.0, PyPI 2.0.0).
2. *Academic Research*: „kanoniczny” start `unconnected`, sprzeczny z artykułem (punkt 2).
3. *Innovation Numbers*: „Fully paper-compliant”; w 2.0.0 deduplikacja przy podziale połączenia nie działa (punkt 3).
4. *Glossary* i *NEAT Overview*: homologiczne geny to geny o tym samym kluczu, excess i disjoint nie są rozróżniane. *Innovation Numbers*: dopasowanie po numerze innowacji. *Config file*: w 2.1 można rozróżnić excess i disjoint. Te strony opisują różne etapy rozwoju biblioteki.
5. *Glossary*: notatka TODO, że brakuje opcji ponownego włączania wyłączonych genów przy krzyżowaniu (np. 25%).
6. *Customization*: stagnacja i reprodukcja opisane jako „explicit fitness sharing”, choć domyślny schemat to normalizacja min-max, a nie dzielenie przez liczebność gatunku.

## 14. Co z tego da się zbliżyć do oryginału w 2.0.0

Przez konfigurację:
- `activation_options = sigmoid`, `activation_mutate_rate = 0`, `aggregation_options = sum`, `aggregation_mutate_rate = 0`, `response_mutate_rate = 0`, `response_replace_rate = 0`, `response_init_stdev = 0`;
- `initial_connection = full_direct`, `num_hidden = 0` (to już mamy);
- `conn_delete_prob = 0`, `node_delete_prob = 0` (bez usuwania struktury);
- `enabled_mutate_rate = 0`;
- `species_fitness_func = max`, `max_stagnation = 15`, `species_elitism = 0`, `elitism = 1`;
- c_d = 1,0, c_w = 0,4, próg 3,0.

Nie da się przez konfigurację (wymaga własnych klas `genome_type`, `reproduction_type`, `species_set_type` albo przejścia na wersję z GitHuba):
- jednostajna perturbacja wag i decyzja o mutacji na poziomie genomu;
- bias jako węzeł wejściowy (można to zasymulować: dodatkowe wejście o stałej wartości 1, bias węzłów zamrożony na 0);
- odległość bez członu węzłowego i kary `enabled`, dopasowanie po innowacji, N = 1 dla małych genomów;
- losowy reprezentant i przydział first-fit;
- dzielenie przez liczebność gatunku bez normalizacji min-max i bez wygładzania;
- reguła „tylko dwa najlepsze gatunki” przy stagnacji populacji;
- elitaryzm tylko dla gatunków > 5, 25% potomstwa bez krzyżowania, krzyżowanie międzygatunkowe;
- dziedziczenie excess/disjoint od obu rodziców przy remisie;
- poprawna deduplikacja podziału połączenia.

Instalacja gałęzi `master` (2.1.0) dałaby część tych opcji, ale to wersja niewydana. Zmienia też kilka domyślnych zachowań (reguła 75%, odległość po innowacji, czyszczenie wiszących neuronów), więc wyniki nie byłyby porównywalne z dotychczasowymi przebiegami, a checkpointy mogłyby wymagać sprawdzenia. To decyzja do podjęcia, nie zalecenie.

## Źródła

- Dokumentacja neat-python („latest”): https://neat-python.readthedocs.io/en/latest/ (strony: academic_research, config_file, innovation_numbers, neat_overview, glossary, faq, customization)
- Kod neat-python 2.0.0 (PyPI, sdist `neat_python-2.0.0.tar.gz`): `genome.py`, `genes.py`, `attributes.py`, `reproduction.py`, `species.py`, `stagnation.py`, `innovation.py`, `population.py`, `activations.py`, `nn/`
- Kod gałęzi `master` (2.1.0, commit `7d9acae`, 23.05.2026): https://github.com/CodeReclaimers/neat-python, w tym `CHANGELOG.md`
- K. O. Stanley, R. Miikkulainen, „Evolving Neural Networks through Augmenting Topologies”, Evolutionary Computation 10(2):99-127, 2002
- K. O. Stanley, R. Miikkulainen, „Efficient Evolution of Neural Network Topologies”, CEC 2002 (plik projektu `Efficient_evolution_of_neural_network_topologies.pdf`)
