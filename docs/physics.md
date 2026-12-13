# Eksperyment kalibracji tarcia (`physics/`)

Pliki: `physics/friction_incline.py` (skrypt), `physics/friction_results.json` (wyniki),
`physics/README.md` (pełny opis, źródła i tabele). Uruchomienie z katalogu głównego:

```
uv run python physics/friction_incline.py
```

Całość trwa kilka sekund (tryb `DIRECT`), z ustawieniami z `SimulationData`.

## Cel

Sprawdzić, jakie tarcie Bullet faktycznie stosuje między stopą A1 a podłożem areny, i dobrać
parametry tak, żeby efektywne tarcie stopy odpowiadało gumie na suchym betonie.

## Metoda

Na nieruchomej równi (12 × 2 × 0,1 m, kąt θ, opcjonalnie obrócona o kąt kursu ψ) puszczane są
z zerową prędkością dwa suwaki z dynamiką kontaktu stopy A1: płaski klocek 0,2 × 0,2 × 0,04 m (1 kg)
i „sanki” z czterech kul o promieniu stopy (0,02 m). Efektywny współczynnik tarcia mierzony jest
dwiema metodami:

1. **Kąt krytyczny** (tarcie statyczne): bisekcja po kącie, przy którym suwak po 2 s ma prędkość
   > 1 cm/s; tg θ_c = μ.
2. **Przyspieszenie** (tarcie kinetyczne): przy θ = 60° dopasowanie paraboli s(t);
   μ = (g sin θ − a) / (g cos θ).

## Wyniki

- **Reguła łączenia:** Bullet mnoży współczynniki dwóch ciał, μ_eff = μ_stopy · μ_podłoża
  (błąd RMS 0,0003; średnia geometryczna 0,158, min 0,196, średnia arytmetyczna 0,275, max 0,669).
- Pomiar nie zależy od kroku czasu, masy ani kierunku poślizgu (tarcie kinetyczne izotropowe).
- Tarcie statyczne jest anizotropowe: na przekątnej osi świata (ψ = 45°) ok. 11% mniejsze; to artefakt
  przybliżenia stożka tarcia dwoma kierunkami w solverze.
- Domyślne tłumienie ciał PyBullet (`linearDamping = angularDamping = 0.04`) działa jak opór zależny
  od prędkości i zawyża pozorne tarcie (0,62 zamiast 0,50 przy 60°, 0,88 przy 75°). Dlatego `Robot`
  zeruje tłumienie korpusu.
- Wartość docelowa dla gumy na suchym betonie: μ = 0,8 (przedział 0,6–1,0), na podstawie tablic
  współczynników tarcia (źródła w `physics/README.md`).

## Zastosowanie w projekcie

Domyślne tarcie wszystkich ogniw A1 w URDF to 0,5, co z podłożem 1,0 dawało stopom tylko 0,5.
Obecnie `A1_ROBOT_SPEC` ustawia tarcie stóp 0,8 i pozostałych ogniw 0,5, a podłoże ma 1,0, więc
stopa ma μ_eff = 0,8 (guma), a korpus i nogi 0,5.

## Uwagi

- Pomiary w `physics/README.md` wykonano na pakiecie `pybullet` 3.2.7 (Linux) i `dt = 1/240 s`;
  projekt używa `pybullet-arm64` 3.2.8 i `dt = 1/480 s`. Wynik nie zależy od kroku czasu, a skrypt
  można uruchomić ponownie, żeby JSON zawierał wynik z bieżącej wersji.
- Materiał stopy A1 (guma) to założenie oparte na źródłach pośrednich, nie na oficjalnej specyfikacji.
