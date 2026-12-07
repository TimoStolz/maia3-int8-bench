# maia3-int8-bench

Prototyp: Vorwärtsdurchlauf von [Maia-3](https://huggingface.co/UofTCSSLab) in Rust, mit fp32 (`gemm`)
und mit einem eigenen int8-Kern. Dieses Repository misst, ob der int8-Kern auf ARM richtig rechnet
und schnell genug ist. Gemessen wird auf den ARM-Runnern von GitHub Actions.

## Rechenkerne (beim Start gewählt)

| CPU | Kern |
|---|---|
| x86_64 mit AVX2 | `vpmaddubsw` + `vpmaddwd` (Vorzeichen per abs/sign) |
| aarch64 mit dotprod (ARMv8.2+) | `sdot`, Lane-Form |
| aarch64 ohne dotprod (Cortex-A53/A72) | `smull` + `sadalp` |
| sonst | einfache Schleife |

Alle Kerne rechnen exakt in Ganzzahlen. `proto selftest` prüft, dass jeder verfügbare Kern bitgleich
mit der Schleife rechnet. Umgebungsvariablen: `NO_DOTPROD=1`, `NO_AVX2=1` und `NO_SIMD=1` erzwingen
schwächere Kerne.

## Genauigkeiten

- `fp32`: alles in float
- `w8a8`: Gewichte int8 je Ausgabespalte, Eingaben dynamisch int8 je Zeile
- `w8a8-ff2f`: wie `w8a8`, aber die zweite Feed-Forward-Schicht mit float-Eingaben
- `w8a8-b32`, `-b64`, `-b128`: wie `w8a8`, aber die Eingaben mit einer Skala je Block von 32, 64
  oder 128 Werten statt je Zeile (wie `Q8_0` in ggml). Der Kern zählt je Block in Ganzzahlen und
  addiert dann in den Registern per fma in float. Verteilungsabstand (23M): 0,5 / 0,6 / 0,7 %,
  mit einer Skala je Zeile 1,0 %

## Ablauf im Workflow

1. Checkpoints von Hugging Face laden, Prüfsumme prüfen (`models.txt`)
2. Mit `export_weights.py` (torch) in das Format des Prototyps umwandeln; das Ergebnis muss
   bitgleich mit dem lokal erzeugten sein
3. Bauen, Selbsttest
4. `bench.sh`: Modelle 5M und 23M, 1 und 2 Threads, alle Genauigkeiten (auf ARM auch ohne
   dotprod), jeweils Median aus 3 Läufen über 200 Stellungen

`data/` enthält die 200 Teststellungen (`inputs.bin`, `elos.bin`) und die Ausgaben der
numpy-Referenz (`<key>.ref`), alle als float32.

## Vergleichswerte: Ryzen 9 5950X (Zen 3, AVX2, ohne VNNI), ms pro Frage

| Modell | Threads | fp32 | w8a8 | w8a8-ff2f |
|---|---|---|---|---|
| 5M | 1 | 10,2 | 10,0 | 9,8 |
| 5M | 2 | 7,4 | 8,4 | 7,2 |
| 23M | 1 | 39,2 | 29,8 | 30,9 |
| 23M | 2 | 25,2 | 21,0 | 20,2 |

Die Maia-3-Gewichte werden nicht mitgeliefert, nur heruntergeladen.

## Lizenz

AGPL-3.0-or-later (siehe `LICENSE`), passend zu Maia-3: Code und Gewichte von
[CSSLab/maia3](https://github.com/CSSLab/maia3) stehen unter AGPL-3.0. Die Referenzausgaben in
`data/` sind mit diesen Gewichten erzeugt.
