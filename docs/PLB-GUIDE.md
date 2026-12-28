# Jak czytać kod PLB

Przewodnik do [PLB, rewizja 9a2da49](https://github.com/center4ml/PLB/tree/9a2da49). Numery linii dotyczą tej wersji. Do pierwszego przejścia wystarczy edytor. Skrypty treningowe i generator danych wykonują kosztowne operacje, więc na razie czytaj ich kod bez uruchamiania.

## Mapa na początek

Wyobraź sobie, że dostajesz jeden wycinek TEM. Chcesz wiedzieć, jak duża była komórka elementarna widocznej struktury. Ekspert może dopasować symulację do zdjęcia. Zespół próbuje nauczyć sieć przewidywać tę wartość bez ręcznego dopasowania.

| Symbol | Co oznacza | Gdzie go spotkasz |
|---|---|---|
| θ | Rozmiar komórki, udział objętościowy kanału i kierunek obserwacji | `params`, `batch_gt_params` |
| S | Obraz syntetyczny z symulatora SPIRE, ewentualnie z nałożonym tłem | `true_synthetic` |
| E | Obraz eksperymentalny z mikroskopu | `true_experimental` |
| G | Generator S → obraz przypominający TEM | `generator_synthetic2experimental` |
| F | Generator E → obraz przypominający symulację | `generator_experimental2synthetic` |
| R | Regresor, który zamienia obraz na pięć liczb | `regressor_model`, a w GAN-ie `prediction_space_cycler` |

```text
1. Nauka regresji      θ → SPIRE → S → R → θ̂              porównaj θ̂ z θ
2. Nauka translacji    S → G → G(S) → F → S′             porównaj R(S′) z R(S)
                       E → F → F(E) → G → E′             porównaj E′ z E
3. Ocena na TEM        E → F → F(E) → R → θ̂              porównaj θ̂ z opisem eksperta
```

To skrót jednej ścieżki przez projekt. W kroku 2 występują też straty obrazowe i adwersarialne. W kroku 6 przewodnika poznasz drugi sposób wykorzystania translacji.

## 1. Skąd biorą się obrazy i etykiety? · 10 min

Zacznij od [losowania parametrów](../external/PLB/spire_data_generation/diamond_generate_dataset.py#L94). Funkcja `get_image_params` wybiera rozmiar komórki, udział objętościowy kanału, kierunek oraz położenie skrawka. [Klient SPIRE](../external/PLB/spire_data_generation/spirepy_client.py#L28) wysyła żądanie do symulatora. Na tym etapie wystarczy znać wejście i wyjście tej funkcji.

Przejdź do [zapisu wyników](../external/PLB/spire_data_generation/diamond_generate_dataset.py#L187). Wiersz o indeksie i w `images_0.npy` odpowiada wierszowi i w `params_0.npy`. Kolejność parametrów opisuje `metadata.json`. [SyntheticDataset](../external/PLB/regression/src/plbregression/synthetic_dataset.py#L60) otwiera pliki przez mapowanie pamięci, odnajduje próbkę i stosuje transformacje.

Po stronie mikroskopu [notebooki PLB_detection](../external/PLB/PLB_detection/) służą do wykrywania struktur, wycinania fragmentów i tworzenia zestawień. Zwróć uwagę na dwie klasy w tym samym pliku.

- [ExperimentalDataset](../external/PLB/regression/src/plbregression/experimental_dataset.py#L17) dostarcza obrazy bez etykiet geometrycznych. Korzysta z niego GAN.
- [ExperimentalDatasetWithParameters](../external/PLB/regression/src/plbregression/experimental_dataset.py#L107) czyta też opis eksperta. Zwraca obraz, parametry i nazwę próbki.

**Sprawdź się.** Czy każda wylosowana wielkość ma być przewidywana? Położenie skrawka zmienia wygląd projekcji, ale nie jest jednym z celów regresji.

## 2. Dlaczego trzy parametry dają pięć liczb? · 10 min

Weź przykład z komórką 80 nm, udziałem 0,25 i kierunkiem (−6, 5, 6). Prześledź [HKLToUnitVector](../external/PLB/regression/src/plbregression/transforms.py#L152).

```text
(−6, 5, 6) → (6, 5, 6) → (5, 6, 6) → (5, 6, 6) / √97
```

Kierunek jest jednym celem opisanym trzema składowymi. Dwie pozostałe liczby są skalarami. [ParamsNormalizer](../external/PLB/regression/src/plbregression/transforms.py#L125) przelicza skalary do skali treningowej. Dla batcha B typowy kształt obrazów po wycięciu to [B, 1, 96, 96], a etykiet [B, 5].

Otwórz [test 48 symetrii](../external/PLB/tests/test_crystallographic_direction.py#L41), a potem [kanonizację](../external/PLB/uvcgan/metrics/crystallographic_direction.py#L20). To najlepszy krótki przykład tego, jak geometria problemu wpływa na kod.

## 3. Jak nauczyć regresor bez GAN-a? · 15 min

Czytaj w tej kolejności.

1. W [train_lightning.py](../external/PLB/regression/train_lightning.py) znajdź `train_dataset`, `regressor` i `trainer.fit`. W konfiguracji Hydra pole `_target_` podaje klasę lub funkcję, a pozostałe pola stają się argumentami. `instantiate` buduje obiekt.
2. [ImageMultiplicationDatasetWithParameters](../external/PLB/regression/src/plbregression/coordinator_dataset.py#L120) mnoży projekcję przez tło i zachowuje parametry źródłowej symulacji.
3. [RegressionLightningModule.forward](../external/PLB/regression/src/plbregression/models/regression_lightning_module.py#L130) przygotowuje obraz, uruchamia sieć i zwraca m.in. `model_output` w skali treningowej oraz `natural_scale_output` w skali fizycznej. [TimmWrapper](../external/PLB/regression/src/plbregression/models/timm_wrapper.py) opakowuje właściwą sieć.
4. [process_batch_supervised](../external/PLB/regression/src/plbregression/models/regression_lightning_module.py#L152) porównuje wynik sieci z etykietą. [AggregatedRMSE](../external/PLB/regression/src/plbregression/parameter_metrics.py#L14) akumuluje błędy z całej epoki.

**Co zostaje po treningu?** Checkpoint regresora potrafiącego odczytywać geometrię z symulacji. W kolejnym etapie zespół ładuje taki model i zamraża jego wagi.

## 4. Gdzie dokładnie pojawia się unpaired I2I? · 10 min

Otwórz obok siebie [konfigurację trzech datasetów](../external/PLB/uvcgan/train/cyclegan_synthetic2real.py#L146) oraz [CoordinatorDataset.__getitem__](../external/PLB/regression/src/plbregression/coordinator_dataset.py#L25).

Indeks przekazany przez DataLoader wskazuje zdjęcie TEM, ponieważ `main_dataset = 1`. Koordynator losuje osobne indeksy dla symulacji i tła. [SyntheticDatasetAdapter](../external/PLB/regression/src/plbregression/coordinator_dataset.py#L60) zwraca sam obraz. Nie próbuje znaleźć zdjęcia TEM o parametrach tej symulacji.

| Element batcha | Znaczenie | Użycie |
|---|---|---|
| `batch[0]` | Czysta projekcja | `pure_synthetic` |
| `batch[1]` | Niezależnie pozyskany wycinek TEM | E |
| `batch[2]` | Tło stałe lub eksperymentalne | S = `batch[0] * batch[2]` |

**Sprawdź się.** Czy można policzyć błąd pikselowy między G(S) a E z tego samego batcha? Obrazy mogą pokazywać zupełnie inne geometrie. Taka strata karałaby generator również za zachowanie właściwej struktury.

## 5. Co właściwie optymalizuje CycleGAN? · 20 min

Zacznij od [ośmiu linii z przepływem obrazów](../external/PLB/uvcgan/models/cyclegan_wrapper.py#L323). Po każdej translacji nazwij domenę i określ, z którego obrazu pochodzi geometria.

| Wynik | Nazwa w kodzie | Interpretacja |
|---|---|---|
| G(S) | `fake_experimental` | Obraz hiperrealistyczny |
| F(G(S)) | `reconstruction_synthetic` | Powrót do symulacji |
| F(E) | `fake_synthetic` | Obraz hipersyntetyczny |
| G(F(E)) | `reconstruction_experimental` | Powrót do TEM |

Dyskryminatory oceniają, czy obrazy wyglądają jak próbki z docelowych domen. Straty cykliczne pilnują, co wraca po dwóch translacjach. [CycleInPredictionSpaceWrapper](../external/PLB/uvcgan/models/cycle_in_prediction_space_wrapper.py#L74) rozszerza trening o zgodność parametrów.

```text
zgodność obrazów S      S            ↔ F(G(S))
zgodność obrazów E      E            ↔ G(F(E))
zgodność parametrów     R(S)         ↔ R(F(G(S)))
```

**Najważniejszy szczegół dla magisterki.** Punktem odniesienia w ostatnim wierszu jest predykcja R(S). Etykieta θ z pliku SPIRE nie trafia do tej straty. Dodatkowo pomiar następuje po pełnym cyklu. Nawet idealny wynik nie dowodzi, że geometria jest widoczna w samym G(S).

Prześledź [zamrożenie R](../external/PLB/uvcgan/models/cycle_in_prediction_space_wrapper.py#L28), [wywołanie R na obu obrazach](../external/PLB/uvcgan/models/cycle_in_prediction_space_wrapper.py#L119), [rozdzielenie strat](../external/PLB/uvcgan/losses/hybrid_cycle_consistency_loss.py#L12) i [podział na skalary oraz kierunek](../external/PLB/uvcgan/losses/cycle_in_parameter_space_loss.py#L21). Zamrożenie wag R nadal pozwala gradientowi przejść przez R do generatorów.

Dopiero teraz zajrzyj do [skryptu eksperymentów](../external/PLB/run_sequence_of_7_experiments.sh#L22). Pierwsze dwa wywołania zmieniają wagę zgodności parametrów z 8 na 16. Do porównania po 1500 epokach pierwszy przebieg zapisuje dodatkowy stan. Skrypt nadpisuje wartości domyślne z [create_config](../external/PLB/uvcgan/train/cyclegan_synthetic2real.py#L336).

## 6. Dwie drogi od TEM do parametrów · 10 min

| Pytanie | Trening na obrazach hiperrealistycznych | Translacja TEM do symulacji |
|---|---|---|
| Co widzi regresor podczas nauki? | G(S) lub mieszanki z S i F(G(S)), z etykietą θ | Symulacje z etykietą θ |
| Co robię z nowym TEM? | Podaję E do regresora przystosowanego do takich obrazów | Najpierw liczę F(E), potem R(F(E)) |
| Gdzie czytać? | [train_lightning_s2r.py](../external/PLB/regression/train_lightning_s2r.py#L94) | [score_gt](../external/PLB/uvcgan/train/compare_checkpoints.py#L576) |

Implementacja pierwszej drogi ma też wariant łączony. [maybe_apply_blending](../external/PLB/regression/src/plbregression/models/regression_model_with_synthetic2real.py#L70) losuje podczas treningu wagi mieszanki. Przy dostępnym generatorze odwrotnym [gałąź eksperymentalna](../external/PLB/regression/src/plbregression/models/regression_model_with_synthetic2real.py#L150) może uśrednić predykcje z E i F(E). Zapisuj, którego wariantu dotyczy wynik.

## 7. Jak czytać ewaluację bez przebijania się przez 4000 linii? · 15 min

Najpierw przeczytaj [opis protokołu](../external/PLB/uvcgan/train/COMPARE_CHECKPOINTS.md). Potem wybierz pytanie i otwórz odpowiednią funkcję.

| Pytanie | Punkt wejścia | Co oznacza wynik |
|---|---|---|
| Który model oceniamy? | [select_checkpoint](../external/PLB/uvcgan/train/compare_checkpoints.py#L367) | Wybór wag według kryterium i ograniczeń |
| Czy obrazy przypominają TEM jako zbiór? | [RealismValidationCallback](../external/PLB/uvcgan/metrics/realism_validation.py#L115), [GaussianMMD](../external/PLB/uvcgan/metrics/distribution_metrics.py#L5) | Różnica rozkładów cech |
| Czy po cyklu R widzi tę samą geometrię? | [validation_step](../external/PLB/uvcgan/models/cycle_in_prediction_space_wrapper.py#L138) | Zgodność dwóch predykcji R |
| Czy R odtwarza opis eksperta? | [score_gt](../external/PLB/uvcgan/train/compare_checkpoints.py#L576) | Błąd na oznaczonych TEM, opcjonalnie po obrotach i odbiciach |
| Czy projekcja z przewidzianych parametrów pasuje do zdjęcia? | [register_by_ncc](../external/PLB/uvcgan/metrics/image_registration.py#L705) | Podobieństwo po dopasowaniu położenia i obrotu |

Przy interpretacji wyników sprawdź trzy rzeczy.

- [Trening regresora](../external/PLB/regression/train_lightning_s2r.py#L193) pokazuje oznaczone TEM podczas walidacji. [Checkpointy val1](../external/PLB/regression/train_lightning_s2r.py#L305) wybiera na syntetykach. Ustal, czy wyniki TEM wpłynęły na decyzje o konfiguracji.
- [Metryka treningowa](../external/PLB/regression/src/plbregression/parameter_metrics.py#L63) liczy kąt między podanymi wektorami. [Ewaluacja offline](../external/PLB/uvcgan/metrics/crystallographic_direction.py#L38) najpierw uwzględnia symetrie. Dla (0,7; 0,6; 0,5) i (0,5; 0,6; 0,7) różnica wynosi odpowiednio 15,5° i około 0°.
- Starszy [evaluate_on_experimental.py](../external/PLB/regression/evaluate_on_experimental.py#L43) wywołuje nieaktualną sygnaturę modelu. Do nauki bieżącego przepływu użyj [forward](../external/PLB/regression/src/plbregression/models/regression_model_with_synthetic2real.py#L117).

## Kto rozwijał poszczególne części?

Poniższy podział wynika z historii commitów do 9a2da49. Git pokazuje autorstwo zmian. Nie przesądza o autorstwie pomysłów ani o obecnych obowiązkach w zespole.

| Osoba według Git | Widoczny wkład | Od czego zacząć rozmowę |
|---|---|---|
| Anna Sliwinska | Notebooki w [PLB_detection](../external/PLB/PLB_detection/), w tym wycinanie obrazów i zestawienie danych | Jak wycinki powiązać ze źródłowymi mikrografami? |
| Marek Bukowicki | Pierwszy generator danych, klient SPIRE, losowanie położenia skrawka, regresja na symulacjach i obrazach hiperrealistycznych | Jak dobierano zakresy parametrów i tła? |
| Szymon Nowakowski | Trening UVCGAN, rozwój regresji, metryki, porównywanie checkpointów, testy i serie eksperymentów | Który zestaw generatorów, regresora i metryk odtwarza wynik referencyjny? |

## Druga lektura

Gdy potrafisz już narysować oba cykle z pamięci, zajrzyj do [maskowania fragmentów w pretreningu](../external/PLB/uvcgan/train/bert_synthetic_only.py#L88), [wnętrza generatora ViTUNet](../external/PLB/uvcgan/models/generator/vitunet.py#L53) i [aktualizacji obu optymalizatorów](../external/PLB/uvcgan/models/cyclegan_wrapper.py#L160).

**Ćwiczenie końcowe.** Załóż, że nowy model potrafi generować wyłącznie G(S). Które elementy wykorzystasz bez zmiany? Nadal możesz tworzyć obrazy z etykietami SPIRE, uczyć na nich regresor i mierzyć realizm. Do policzenia F(E) i oceny pełnego cyklu potrzebujesz dodatkowo mapowania odwrotnego. To rozróżnienie przyda się przy projektowaniu wspólnej ewaluacji metod do magisterki.
