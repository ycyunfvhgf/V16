# Piston16 2.8 Selenium

Derived from **V16 2.7** (same NNUE net and search skeleton), renamed and with
a new quiet-move ordering signal.

```
piston16-2.8-selenium-avx2-bmi2-pext.exe   28,073,890 B   AVX2 + BMI2 (PEXT), x86-64-v3  <- default
piston16-2.8-selenium-avx512.exe           28,085,666 B   AVX-512, x86-64-v4
piston16-2.8-selenium.exe                  28,073,890 B   same binary as the AVX2 build
```

* UCI id: `Piston16 2.8 Selenium` (author `v16`).
* The 25 MB NNUE net is linked into the executable; no side-car `.nnue` is
  needed to run. `EvalFile` still exists for an optional override.
* `src/` has the full source, `build_one_exe.cmd`, the net, and the generated
  `nnue_embed.S`.

## What changed vs V16 2.7

* **Continuation history for quiet moves** (the actual 2.8 change):
  * two context tables, 1-ply and 2-ply: `[prev piece][prev to][this piece][this to]`,
    `int16` with the same gravity update as the main history;
  * quiet-move ordering adds `(cont1 + cont2) / 2` to the main history score;
  * a quiet beta cutoff rewards the move in both context tables and penalizes
    the quiet moves searched before it;
  * null-move contexts are masked so a null move is never treated as the
    predecessor of a real move.
* Engine identity renamed from `V16V2.7 Superhuman Pulsar` to
  `Piston16 2.8 Selenium`; source and binary names follow the new name.
* **int16 NNUE accumulators** (replacing int32): one perspective is
  `l0b + one weight row per piece` (at most 32 rows), and this net clips its
  weights so the worst case is `248 + 32×497 = 16,152` (and `-13,136` on the
  negative side), which fits int16. The accumulator add/sub now uses
  `_mm256_add_epi16`/`_mm256_sub_epi16` and `ksave` is int16, halving
  accumulator memory and SIMD ops. The values are widened back to int32 only
  for the SCReLU/output dot, so eval is bit-identical. `load()` now rejects a
  net whose worst-case accumulator sum would overflow int16.
* Search/eval constants, NNUE net, time management and UCI surface are
  otherwise unchanged.

## Eval correctness

int16 and int32 builds return **identical** static eval on all tested FENs
(startpos 70, Kiwipete -171, midgame -361, tactical 251, rook endgame 1088,
bare kings 60, …), and the `verify` debug command confirms incremental
accumulators match a full refresh.

## Magic bitboards

V16 2.7 already used magic bitboards, so there was no mailbox-to-magic
conversion to make:

* `initMagic()` builds rook/bishop occupancy masks and attack tables;
* on BMI2 builds the index is `_pext_u64`, otherwise a runtime-generated
  magic multiplier is used;
* sliders, knights and kings are generated from bitboards in `genMoves()`.

The `sq[64]`/`col[64]` mailbox arrays remain for make/unmake and NNUE updates,
but move generation is not mailbox-based.

## Verification

* Perft matches V16 2.7 exactly on startpos (d5 = 4,865,609), Kiwipete
  (d4 = 4,085,603), position 3 (d5 = 674,624), position 4 (d4 = 422,333) and
  position 5 (d4 = 2,103,487).
* 5-position fixed-depth benchmark, 1 thread, 256 MB hash. int32 and int16
  search identical trees (same node counts), so the int16 change buys speed,
  not different moves:

| depth | 2.7 nodes | 2.8 nodes | 2.7 time | 2.8-int32 | 2.8-int16 |
|-------|-----------|-----------|----------|-----------|-----------|
| 14 | 4,177,705 | 3,411,919 | 4.8 s | 3.8 s | 3.3 s |
| 16 | 11,016,528 | 7,928,983 | 11.5 s | 9.0 s | 8.0 s |

The continuation history is roughly 18–28% fewer nodes on the test suite. The
int16 accumulators add ~13–17% NPS on top (d14 ≈ 897k → 1,048k, d16 ≈ 877k →
991k). Neither is a verified Elo number; that needs match play.

## Build

```bat
cd src
build_one_exe.cmd v16v2.nnue ..\piston16-2.8-selenium-avx2-bmi2-pext.exe x86-64-v3
build_one_exe.cmd v16v2.nnue ..\piston16-2.8-selenium-avx512.exe x86-64-v4
```

## Head-to-head vs V16 2.7 - "The Forge of the Anvil"

830 games, FIDE endings (3-fold, 50-move, insufficient material), fixed
movetime per move, Threads=1, Hash=64, 20 openings each played as both colours.
Full PGNs are in `matches/`.

| Gauntlet | Games | 2.8 W-D-L | Score | Elo (2.8 - 2.7) |
|----------|-------|-----------|-------|------------------|
| 100 ms/move | 500 | +159 =232 -109 | 55.0% | +35 [+4, +66] |
| 1000 ms/move | 230 | +46 =162 -22 | 55.2% | +36 [-8, +82] |
| 5000 ms/move | 100 | +12 =80 -8 | 52.0% | +14 [-55, +84] |
| **Combined** | **830** | **+217 =474 -139** | **54.7%** | **+33 [+9, +57]** |

So 2.8 is measurably stronger overall (~+33 Elo, 95% CI +9 to +57), and the
edge is clearest at fast controls. The 5000 ms sample is only 100 games with
80 draws, so that control alone does not prove the difference.
