# splash-m1-tuned

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A performance-tuned fork of [`paperniuk/splash`](https://github.com/paperniuk/splash) — the unofficial Apple Silicon M1/M2 (Apple7/Apple8) port of [Inco's Splash](https://github.com/incoai/splash) — focused on GGUF `Q4_K`/`Q6_K`/`AF4G64` decode, prefill, and speculative drafting throughput across supported models on M1-series Macs (profiled on a **24-core M1 Max**).

**On an M3 or newer, use official Splash:** `brew install incoai/tap/splash`. Nothing here is faster on M3+.

---

## What's changed over `paperniuk/splash` (`m1` / `1.9.1-m1`)

Built on top of `paperniuk/splash` (`b0390f3f`) with the following Apple7/8 kernel, calibration, and runtime optimizations:

- **In-threadgroup K4 reduction for narrow projections (`linear_gguf_sgmatrix.metal`, `LinearGguf.cpp`)**: Added compile-time `gguf_decode_sgf_k4_*` kernels (`16` columns/TG, 4 simdgroups splitting `K` and reducing in threadgroup SRAM unioned with `coefs`) for narrow Apple7/8 register projections (`N <= 2048`), eliminating global Split-K partials and atomic barriers at `S=4` and cutting global splits by `4×` at `S>=8` across all models while keeping `64`-column L1 activation reuse intact on wider matrices.
- **`nibble_subnormal` 4-bit GGUF decode (`linear_gguf_sgmatrix.metal`)**: Replaced per-pair shift/OR `nibble_operand` unpacking for 4-bit single-plane formats (`Q4_K`, `q4ku`, `Q4_1`, `Q4_0`, `AF4G32`) with subnormal float closing (`code * 2^-24` scaled by `2^24 * s, m`), matching `AF4G64` and `gguf_linear_mma.metal`.
- **4-bit decode pipeline tuning (`linear_gguf_sgmatrix.metal`)**: Kept `WeightStream` (`kGroupPipeline`) for `IQ3_S`/`IQ3_XXS` while disabling it on 4-bit formats, avoiding a `+16.5%` single-lane (`R8`) `Q4_K` regression on 24-core M1 Max.
- **Apple7 split-K register-tier calibration (`KernelCalibration.hpp`)**: Added `kApple7RegisterTiers` for Apple7/8 GGUF register projections instead of reusing M3 Max tiers (adjusts split counts for attention Q/Gate/K, O, and V projections while keeping Gate+Up and FFN Down optimal).
- **Prefill `MmaK4Meta` + nibble pair-table (`gguf_mma_tile.h`, `gguf_linear_mma.metal`)**: Enabled `Codes=true` in `gguf_prefill_mma` and `gguf_prefill_mma_split` so `Q4_K` prefill unpacks the 12-byte scale header once per superblock and uses the nibble pair-table path, alongside meta-header prefetching and faster `IQ3_XXS` staged dequant.
- **Multi-tier self-adapting draft vocabulary starting at 32K (`DFlashDraft.cpp`, `Sampling.h`, `MuseGlimmer.hpp`)**: Extended DFlash2 draft heads from 3 to up to 5 nested zero-copy prefix+tail tiers automatically generated on large BPE vocabularies (Qwen `33K → 66K → 96K → 149K → 248K`, Muse Glimmer `35K → 49K → 78K → 106K → 202K`), widening smoothly on rare tokens and shrinking back over Splash's 64-token rolling window.
- **Counter & periodic-stride prompt lookup (`LookupProposals.cpp`, `Runtime.cpp`)**: Extended prompt lookup beyond verbatim n-gram copies to extrapolate periodic arithmetic progressions and multi-digit decimal counter carries across all models.
- **Additional Apple7/8 decode & attention improvements**: Single-command-buffer decode steps, one-pass Gate+Up splits and mixed-format QKV fusion, uniform `Q4_K`/IQ3 decode kernels, and fused normalization / NoPE QKV prep / register paged-attention optimizations.

---

## Benchmark snapshot (24-core M1 Max)

Measured on a **24-core Apple M1 Max** running Muse Glimmer 1.5 30B (`Q4_K_M` GGUF) with local `draft-int4`, `mmproj` (`F16`), and `--kv-format q4_gs32_zpf16`, comparing `paperniuk/splash` (`m1` `b0390f3f`) against `splash-m1-tuned`:

| Metric | `paperniuk/splash` (`b0390f3f`) | `splash-m1-tuned` | Delta |
|---|---:|---:|---:|
| ANE startup calibration | 116.7 s (3 refusals, 0.56 share) | **73.9 s** (0 refusals, 0.64 share) | **−36.7%** |
| Warmup decode: 1 lane `2:8` | 125.44 ms | **118.41 ms** | **−5.6%** |
| Warmup decode: 1 lane `8:8` | 134.97 ms | **120.55 ms** | **−10.7%** |
| Warmup decode: 1 lane `16:16` | 212.55 ms | **197.55 ms** | **−7.1%** |
| Warmup decode: 2 lanes `32:16` | 390.98 ms | **373.27 ms** | **−4.5%** |
| Warmup decode: 3 lanes `32:16` | 401.58 ms | **382.06 ms** | **−4.9%** |
| Warmup decode: 4 lanes `32:8` | 417.59 ms | **391.05 ms** | **−6.4%** |
| Warmup decode: 4 lanes `64:16` | 736.70 ms | **703.43 ms** | **−4.5%** |
| Cold prefill (`624` tok, own prefill) | 4,049.6 ms | **3,856.2 ms** | **−4.8%** |
| Cold prefill (`7,920` tok, own prefill) | 47,602.0 ms | **39,765.8 ms** | **−16.5%** |
| Real-world decode (`8K–10K` ctx, uncontended) | ~158 ms/cycle | **~147–149 ms/cycle** | **−6.3% ms/cycle (+6.7% tok/s)** |

*(Single-machine end-to-end runs; holds `154–157 ms/cycle` (`35–39 tok/s`) all the way out to 22K context, with single-request peaks up to `42.8 tok/s` at `6.5 tok/cycle`.)*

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
  --mmproj /path/to/muse_glimmer_dir/mmproj-Muse-Glimmer-1.5-30B-F16.gguf \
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

Licensed under **Apache-2.0** — see [LICENSE](LICENSE). The GGUF kernels include MIT-licensed material from llama.cpp — see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
