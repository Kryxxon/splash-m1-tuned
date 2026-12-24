# splash-m1-tuned

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A performance-tuned fork of [`paperniuk/splash`](https://github.com/paperniuk/splash) — the unofficial Apple Silicon M1/M2 (Apple7/Apple8) port of [Inco's Splash](https://github.com/incoai/splash) — focused on GGUF `Q4_K`/`Q6_K` decode, prefill, and Muse Glimmer 1.5 30B throughput on M1-series Macs (specifically profiled on a **24-core M1 Max**).

**On an M3 or newer, use official Splash:** `brew install incoai/tap/splash`. Nothing here is faster on M3+.

---

## What's changed over `paperniuk/splash` (`m1` / `1.9.1-m1`)

This branch builds on `paperniuk/splash` (`b0390f3f`) and incorporates the Apple7/8 kernel commits from [`AxxzyWasTaken/splash`](https://github.com/AxxzyWasTaken/splash) (`opt/muse-glimmer-m1-max`), plus the following A/B-verified changes:

### Added in `splash-m1-tuned`
- **`nibble_subnormal` 4-bit GGUF decode (`linear_gguf_sgmatrix.metal`)**: Replaced per-pair shift/OR `nibble_operand` unpacking for 4-bit single-plane formats (`Q4_K`, `q4ku`, `Q4_1`, `Q4_0`, `AF4G32`) with subnormal float closing (`code * 2^-24` scaled by `2^24 * s, m`), matching `AF4G64` and `gguf_linear_mma.metal`.
- **Disabled `WeightStream` (`kGroupPipeline`) on 4-bit decode formats (`linear_gguf_sgmatrix.metal`)**: Kept `WeightStream` for `IQ3_S`/`IQ3_XXS` while turning it off for 4-bit formats, eliminating a `+16.5%` single-lane (`R8`) `Q4_K` regression on 24-core M1 Max.
- **Apple7 split-K register-tier calibration (`KernelCalibration.hpp`)**: Added `kApple7RegisterTiers` for Apple7/8 GGUF register projections instead of reusing M3 Max tiers (adjusts split counts for attention Q/Gate/K, O, and V projections while keeping Gate+Up and FFN Down optimal).
- **Prefill `MmaK4Meta` + nibble pair-table (`gguf_mma_tile.h`, `gguf_linear_mma.metal`)**: Enabled `Codes=true` in `gguf_prefill_mma` and `gguf_prefill_mma_split` so `Q4_K` prefill unpacks the 12-byte scale header once per superblock and uses the nibble pair-table path.
- **Two-tier zero-copy draft vocabulary for Muse Glimmer 1.5 30B (`MuseGlimmer.hpp`)**: Added adaptive draft-head slicing over Muse Glimmer's frequency-ordered BPE vocabulary (`106,496` rows wide / `49,152` rows narrow including the `2,048` special tokens in `[200000, 202048)`), cutting the `Q6_K` draft head R8 projection from `6.16 ms` to `1.49 ms` (−75.8%).

### Inherited from `AxxzyWasTaken/splash` (`opt/muse-glimmer-m1-max`)
- Single-command-buffer decode steps on Apple7/8 (`9501aee4`).
- One-pass Gate+Up splits and mixed-format QKV fusion (`4241a949`).
- Apple7/8 GGUF register decode, IQ3 kernels, and uniform `Q4_K` (`9f1295eb`, with 4-bit `WeightStream` fixed above).
- Prefill MMA meta-header prefetching and faster `IQ3_XXS` staged dequant (`e5b95e1c`).
- Fused normalization, NoPE QKV prep, and register paged-attention optimizations (`b536fe73`).

---

## Benchmark snapshot (24-core M1 Max)

Measured on a **24-core Apple M1 Max** running `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` with local `draft-int4`, `mmproj` (`F16`), and `--kv-format q4_gs32_zpf16`, comparing `paperniuk/splash` (`m1` `b0390f3f`) against `splash-m1-tuned`:

| Metric | `paperniuk/splash` (`b0390f3f`) | `splash-m1-tuned` | Delta |
|---|---:|---:|---:|
| ANE startup calibration | 116.7 s (3 refusals, 0.56 share) | **69.6 s** (0 refusals, 0.64 share) | **−40.4%** |
| Warmup decode: 1 lane `2:8` | 125.44 ms | **119.66 ms** | **−4.6%** |
| Warmup decode: 1 lane `8:8` | 134.97 ms | **121.08 ms** | **−10.3%** |
| Warmup decode: 1 lane `16:16` | 212.55 ms | **205.57 ms** | **−3.3%** |
| Warmup decode: 4 lanes `32:8` | 417.59 ms | **398.46 ms** | **−4.6%** |
| Warmup decode: 4 lanes `64:16` | 736.70 ms | **704.98 ms** | **−4.3%** |
| Cold prefill (`624` tok, own prefill) | 4,049.6 ms | **3,961.3 ms** | **−2.2%** |
| Cold prefill (`7,920` tok, own prefill) | 47,602.0 ms | **42,764.4 ms** | **−10.2%** |
| Real-world decode (`8K–10.4K` ctx, uncontended) | ~158 ms/cycle | **~149.5 ms/cycle** | **−5.4% ms/cycle (+5.7% tok/s)** |

*(Single-machine end-to-end runs; real-world tok/s varies with speculative draft acceptance, reaching up to `42.8 tok/s` at `6.5 tok/cycle` on 10.3K context.)*

---

## Build from source

Requires macOS 26.4+ and Xcode with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain` if missing).

```bash
git clone https://github.com/Kryxxon/splash-m1-tuned.git
cd splash-m1-tuned
make -j4
```

This builds `./build/splash` and `./build/splash.metallib` (with `./splash` wrapper at the repo root).

---

## Usage

### Serving a local GGUF model (example: Muse Glimmer 1.5 30B)

```bash
./splash serve \
  --model AtomicChat/muse-glimmer-1.5 \
  --model-dir /path/to/muse_glimmer_dir \
  --draft-model /path/to/muse_glimmer_dir/draft-int4 \
  --mmproj /path/to/muse_glimmer_dir/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf \
  --kv-format q4_gs32_zpf16
```

- Pass `--language-only` (and omit `--mmproj`) for text-only sessions to save ~3.85 GB of memory.
- Omit `--draft-model` to let Splash use the default BF16 draft (repacked to `AF4G64`).
- OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages endpoints are served on `http://127.0.0.1:8000`.
- Run `./splash serve --help` for the full list of options.

### M1/M2 flags to keep in mind

- **`--prefill-mode bounded`** (default): Keeps prefill GPU command buffers within `--prefill-bound-ms` (default 2s) so macOS does not abort long prompts (`ImpactingInteractivity`). Do not use `--prefill-mode full` on M1/M2.
- **Neural Engine FFN split**: Dense models (27B / Muse Glimmer 30B) calibrate GPU+ANE FFN splits on first start and cache the result. Use `--disable-ane` to keep FFN prefill strictly on the GPU, or `--ane-ffn-share` to override manually.
- **`--kv-format`**: Keep INT8 default or `--kv-format q4_gs32_zpf16` (for Muse Glimmer) / `--kv-format nvfp4` (for Qwen4); `--kv-format bf16` uses twice the memory and is slower on M1/M2.

---

## Running tests

```bash
make build/engine-tests/gguf-projection \
     build/engine-tests/family-values \
     build/engine-tests/draft-vocabulary \
     build/engine-tests/model-execution-plans \
     build/engine-tests/draft-head \
     build/engine-tests/muse-glimmer-target \
     build/engine-tests/kernel-selection

./build/engine-tests/gguf-projection --library build/splash.metallib --formats q4k,q40,q41,q5k,q6k,af4g64
./build/engine-tests/gguf-projection --library build/splash.metallib --mode prefill --formats q4k,q40,q41,af4g64
./build/engine-tests/family-values
./build/engine-tests/draft-vocabulary
./build/engine-tests/model-execution-plans
./build/engine-tests/draft-head --library build/splash.metallib
./build/engine-tests/muse-glimmer-target --library build/splash.metallib
./build/engine-tests/muse-glimmer-target --library build/splash.metallib bitwise
./build/engine-tests/kernel-selection --library build/splash.metallib
```

---

## Credits & License

- Original Splash engine, models, and draft models: **[Inco (`incoai/splash`)](https://github.com/incoai/splash)**.
- M1/M2 port and Apple7/8 Metal & ANE foundation: **[`paperniuk/splash`](https://github.com/paperniuk/splash)** and its contributors (`@ghisguth`, `@sady4850`, `@wtfsayo`, `@abssoul`, `@airiclenz`, `@UtmostMaker`, `@brobert1984`, `@CarloArpini`).
- Upstream Apple7/8 optimization branch (`opt/muse-glimmer-m1-max`): **[`AxxzyWasTaken/splash`](https://github.com/AxxzyWasTaken/splash)**.

Licensed under **Apache-2.0** — see [LICENSE](LICENSE). The GGUF kernels include MIT-licensed material from llama.cpp — see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
