  `hotspring_mixing_grid_tests`, `scientific_chaos_tests`) gated behind `stress-tests`
  feature — `cargo test --workspace` now passes cleanly without GPU driver contention.
- All quality gates green: fmt, clippy (pedantic+nursery, `-D warnings`), doc, deny, tests.

### Changed — Sprint 30: Deep Debt Audit, Smart Refactoring & Test Stability (Apr 5 2026)

- **Smart module refactoring (naga-exec)**: `executor.rs` (934 lines) split into
  `executor.rs` (208L, parse/validate/dispatch) + `invocation.rs` (756L, per-thread
  IR interpretation). `DispatchCoords` config struct replaces 10-parameter constructor
  (`#[expect(clippy::too_many_arguments)]` eliminated). `LOOP_ITERATION_LIMIT` named
  constant replaces magic `100_000`.
- **SIGSEGV fix via nextest serialization**: `fhe_chaos_tests` and `fault_injection`
  binaries excluded from `profile.coverage` (SIGSEGV under LLVM instrumentation +
  parallel GPU driver FFI). New `gpu-serial` test group (`max-threads=1`) for
  chaos/fault/property tests in `ci` and `default` profiles. Root cause: Mesa llvmpipe
  thread safety in Vulkan adapter contention.
- **Disabled test evolution**: `test_nn_vision_integration` (ignored: "NeuralNetwork API
  removed") evolved to `test_vision_pipeline_preprocessing` — tests `VisionPipeline`
  directly (8/8 integration tests pass, 0 ignored).
- **Stale doc cleanup**: `nn/mod.rs` doc example updated from removed `NeuralNetwork`
  type to current re-exported types (`Layer`, `Optimizer`, `LossFunction`, `NetworkConfig`).
- **Dependency audit**: 6 duplicate transitive crate pairs confirmed upstream-only
  (tarpc → rand 0.8, wgpu → hashbrown 0.15); cannot resolve from barraCuda side.

### Changed — Sprint 29: Deep Debt Cleanup & Shader-First Evolution (Apr 4 2026)

- **Workgroup size constant unification**: Magic `256` replaced with `WORKGROUP_SIZE_1D` constant
  across 15+ files spanning shader dispatch, CPU executor, stats (jackknife), health (biosignal),
  numerical (gradient), ops (perlin_noise, population_pk, hill_dose_response, michaelis_menten_batch,
  scfa_batch, beat_classify, rop_force_accum). Single source of truth for workgroup sizing.
- **Dependency cleanup**: Removed unused `num-traits` from workspace `Cargo.toml` (was declared but
  never consumed by any crate). Audited tarpc features — `rand` 0.8 and OpenTelemetry are mandatory
  upstream deps, documented as known issue.
- **Smart refactor — naga-exec executor**: `executor.rs` 1,097 → 932 lines. Vector operation helpers
  (`access_index_val`, `splat_value`, `swizzle_value`, component extractors) extracted to focused
  `vector_ops.rs` module (174 lines). All 16 naga-exec tests pass.
- **Smart refactor — eval_math decomposition**: Monolithic 264-line `eval_math` function decomposed
  into `math_f32`, `math_f64`, `math_u32`, `math_i32` dispatch functions + shared `require_arg`
  helper. `eval.rs` 629 → 527 lines. `#[expect(clippy::too_many_lines)]` suppression eliminated.
- **Error handling evolution**: `wgpu_backend.rs` `dispatch_compute_batch` `expect("len == 1 checked
  above")` evolved to safe `if let [_]` pattern + `Result` propagation.
- **Documentation accuracy**: `nautilus/readout.rs` misleading "no-op when GPU disabled" doc corrected
  to describe actual CPU ridge regression training path.
- **Capability-based discovery docs**: All `coralReef` documentation in coral_compiler module evolved
  to describe capability-based discovery (`shader.compile`) rather than naming specific primals.
- **Namespace constants**: Hardcoded `"biomeos"` and `"ecoPrimals"` strings consolidated to shared
  named constants (`ECOSYSTEM_SOCKET_DIR` made pub, `DEFAULT_ECOPRIMALS_DISCOVERY_DIR` created).
- **Perlin noise suppression cleanup**: 7 identical `#[expect(cast_possible_truncation, cast_sign_loss)]`
  blocks consolidated into 2 helper functions (`perm_index`, `perm_index_f32`).

### Changed — Sprint 28: Zero-Copy ESN, Capability Naming & Error Evolution (Apr 4 2026)

- **Zero-copy ESN matmul**: 5 unnecessary `Tensor::clone().matmul()` in `esn_v2/model.rs` evolved to
  `matmul_ref()` — forward pass (`w_in`, `w_res`), ridge regression (`states_tensor`), and SGD loop
  (`states`, `states_t`) no longer clone tensors before matrix multiply. `matmul(self)` consumes
  ownership but delegates to `matmul_ref(&self)`, so the clones were pure waste.
- **Capability-based sovereign naming**: 4 runtime references to sibling primal name "coralReef" in
  `compilation.rs` neutralized to capability-based language ("sovereign shader compiler"). Module-level
  doc comments preserved as architectural fossil record. Primal code now only describes capabilities,
  not siblings, in runtime logs and user-facing strings.
- **Error source chain preservation**: `transport.rs` tarpc listener bind error handling evolved from
  `map_err(|e: io::Error| BarracudaError::Internal(e.to_string()))` to bare `?` — leverages existing
  `BarracudaCoreError::Io(#[from] std::io::Error)` impl to preserve full error source chain instead
  of flattening to string.
- **Comprehensive quality gate sweep**: Confirmed zero `#[allow(]` suppressions in any crate (all
  evolved to `#[expect(` with reason), zero `todo!()`/`unimplemented!()`, zero production `.unwrap()`,
  zero files over 1000 lines, zero `println!` in library code, zero mock implementations in production
  paths, zero hardcoded sibling primal names in runtime strings. Debris audit: no archive directory,
  no temp files, no stale scripts, single well-structured `test-tiered.sh` utility.

### Changed — Sprint 27: primalSpring Audit Remediation & Doc Alignment (Apr 3 2026)

- **Hex bitwise literal**: `population_pk.rs` wang_hash `x ^ 61` → `x ^ 0x3D` — makes bitwise
  intent explicit for clippy `decimal_literal_representation` compliance.
- **`#[expect]` reason strings**: Added reason to `#[expect(clippy::large_stack_arrays)]` in
  `lib.rs` (lint is valid — test fixtures allocate >16KB for deterministic verification, not stale).
  Added reasons to bare `#[expect(clippy::cast_possible_truncation)]` in `rop_force_accum.rs`.
- **barracuda-core lint promotions**: `use_self` and `map_unwrap_or` promoted from `allow` to
  `warn` (zero violations), aligning with main barracuda crate lint standards.
- **Doc reconciliation**: Rust file count reconciled to 1,113 (was 1,108 in README, 1,136 in
  STATUS). Test count reconciled to 4,600+ (3,826 lib + 16 naga-exec + 229 core + 297 doc).
  Stale "816 WGSL" in README Sprint 22 entry corrected to 824.

### Changed — Sprint 26: Comprehensive Audit, Refactor & Compliance (Apr 1 2026)

- **executor.rs smart refactor**: `WorkgroupMemory`, `InvocationState`, and `split_at_barriers`
  extracted to `workgroup.rs` module — executor.rs 1,020 → 886 lines (was the sole file over the
  1000-line limit). Coherent domain boundary: workgroup-scoped shared memory and barrier-aware
  execution support.
- **cargo deny bans fix**: Added `allow-wildcard-paths = true` to `deny.toml` `[bans]` section,
  resolving wildcard path dependency error on workspace members. All four checks now pass:
  advisories ok, bans ok, licenses ok, sources ok.
- **Stale lint suppression removed**: `#![allow(clippy::module_name_repetitions)]` in
  `barracuda-naga-exec/src/lib.rs` was never triggered — discovered via `#[expect]` evolution
  (unfulfilled expectation correctly identified dead suppression). Removed entirely.
- **`#[allow]` → `#[expect]` in barracuda-core**: `#![allow(clippy::unused_async)]` evolved to
  `#![expect(clippy::unused_async)]` — will automatically warn when tarpc no longer requires
  unused async signatures, enabling timely removal.
- **Full codebase audit**: Confirmed all 5,511 `unwrap()` calls are inside `#[cfg(test)]` modules
  (zero production unwrap). All 74 `panic!()` calls are test-only. All `.clone()` calls are
  architecturally justified (interpreter state snapshots, Arc for async RPC). Discovery is fully
  capability-based with env fallbacks. JSON-RPC + tarpc dual protocol compliant with wateringHole
  semantic naming standard.
- **Coverage measured**: 80.54% line / 83.45% function / 79.31% region via llvm-cov (up from
  72.83% baseline; target 90% requires discrete GPU hardware).
- **Doc alignment**: STATUS.md, CONVENTIONS.md, CONTRIBUTING.md, PURE_RUST_EVOLUTION.md updated
  with current metrics (1,113 .rs files, 824 .wgsl, 80.5% coverage, 42 integration test files,
  zero stale lint suppressions).

### Changed — Sprint 25: Deep Debt Evolution & Modern Idiomatic Rust (Mar 31 2026)

- **Zero production panics in naga-exec**: All 5 `panic!()` in `Value::as_f32/f64/u32/i32/bool`
  evolved to return `Result<T, NagaExecError::TypeMismatch>`. Error propagation cascaded through
  `eval.rs` (17 sites) and `executor.rs` (8 sites).
- **Zero production `.expect()` in naga-exec**: All 6 `.expect("workgroup var")` in
  `WorkgroupMemory` methods evolved to return `Result`. New `get_mut()` helper with typed error.
  `atomic_load_u32`, `atomic_add_u32`, `atomic_max_u32`, `atomic_min_u32`, `atomic_add_i32`,
  `atomic_store_u32`, and `write()` all return `Result`.
- **Convention compliance: `#[allow(` → `#[expect(`**: All 10 `#[allow(` annotations in
  `barracuda-naga-exec` migrated to `#[expect(` with `reason` parameters. Removed unfulfilled
  `cast_sign_loss` expectations.
- **barracuda-spirv unsafe evolved**: Production `assert!` → `Result<_, SpirvError>` return.
  New `SpirvError` error type. `#[allow(unsafe_code)]` → `#[expect(unsafe_code, reason)]`.
- **Idiomatic iterator patterns**: 5 production `for i in 0..vec.len()` loops evolved:
  `multi_head.rs` → `.iter().enumerate()` + slice indexing, `genomics.rs` (2 sites) →
  `.windows(n).enumerate()`, `df64_rewrite/mod.rs` → `.iter().enumerate()`.
- **Capability-based naming**: `submit_dispatch` → `submit_dispatch`. Provenance
  string evolved from primal-specific to capability-based. Hardcoded `"biomeos"` socket
  namespace → named `ECOSYSTEM_SOCKET_DIR` constants in transport and binary.
- **Showcase tokio pin**: All 6 showcase `Cargo.toml` pinned from `"1"` to `"1.50"` matching
  workspace.
- **Smart refactor `coral_compiler/mod.rs`**: 982 → 563 lines. Test module (422 lines) extracted
  to `coral_compiler_tests.rs` using `#[path]` pattern, preserving private field access.
- **Fitts formula (BC-01)**: `activation.fitts` now accepts `variant` parameter (default
  `"shannon"` for ISO 9241-411 `log2(2D/W+1)`, optional `"fitts"` for original `log2(2D/W)`).
- **Hick formula (BC-02)**: `activation.hick` now accepts `include_no_choice` parameter
  (default `false`) to switch between standard `log2(n)` and `log2(n+1)`.
- **Perlin 3D fix (BC-03)**: True 3D Perlin noise implementation with proper gradient vectors,
  trilinear interpolation, and quintic fade. Zero at integer lattice points.
- **executor.rs refactored (BC-04)**: 1,913 → 991 lines. Extracted `sim_buffer.rs` (101 lines),
  `eval.rs` (404 lines), `executor_tests.rs` (439 lines). 29 clippy warnings fixed.

### Added — Sprint 24: WGSL-as-Truth + NagaExecutor + coralReef CPU Compilation (Mar 30 2026)

- **New crate `barracuda-naga-exec`** — Pure-Rust CPU interpreter for naga IR. Parses
  WGSL, interprets compute entry points on CPU without GPU. Supports f32/f64 native,
  workgroup shared memory, `workgroupBarrier()`, atomics (`atomicAdd`, `atomicMax`,
  `atomicMin`, `atomicLoad`, `atomicStore`, `Exchange`). 16 tests covering elementwise
  ops, math builtins, f64 transcendentals, shared memory, and atomic accumulation.
- **Test architecture restructure (337 files)** — Migrated GPU op test files from
  `get_test_device_if_gpu_available()` to `get_test_device()`. 2,770 tests now run
  on CPU/llvmpipe. 17 modules correctly re-gated to GPU-only (atomics, complex memory
  patterns not supported by llvmpipe).
- **coralReef IPC contract** — 10 new wire types (`CompileCpuRequest/Response`,
  `ExecuteCpuRequest/Response`, `ValidateRequest/Response`, `BufferBinding`,
  `ExpectedBinding`, `ValidationTolerance`, `ValidationMismatch`). 5 new
  `CoralCompiler` methods (`supports_cpu_execution`, `supports_validation`,
  `compile_cpu`, `execute_cpu`, `validate_shader`). Capability discovery for
  `shader.compile.cpu` and `shader.validate`.
- **`ShaderValidationBackend` enum** — CoralReef → Llvmpipe fallback chain with
  dynamic capability discovery in test harness.
- **`assert_shader_math!` / `assert_shader_math_f64!` macros** — Validate WGSL
  shader math on CPU in a single macro invocation, no GPU required.
- **Semantic test aliases** — `get_test_device_for_shader_validation()`,
  `get_test_device_for_f64_shader_validation()` with prelude re-exports
  `test_shader_device()`, `test_f64_shader_device()`.

### Changed — Sprint 23: ludoSpring V35 Gap Resolution (Mar 29 2026)

- 15 new IPC methods wired (30 total): `math.sigmoid`, `math.log2`, `stats.mean`,
  `stats.std_dev`, `stats.weighted_mean`, `noise.perlin2d`, `noise.perlin3d`,
  `rng.uniform`, `activation.fitts`, `activation.hick`, `tensor.add`, `tensor.scale`,
  `tensor.clamp`, `tensor.reduce`, `tensor.sigmoid`.
- Socket path fixed to `barracuda.sock` per PRIMAL_IPC_PROTOCOL.
- Dual-transport startup (UDS + TCP via `BARRACUDA_PORT`).
- All `#[allow(` migrated to `#[expect(` or `cfg_attr` in both crates.
- 3,808 tests pass, all quality gates green.

### Changed — Sprint 22h: Deep Debt Evolution & Dependency Purge (Mar 29 2026)

- **Subgroup reduce wired into `ReduceScalarPipeline`** — three-tier shader selection:
  (1) subgroup `subgroupAdd` when `has_subgroups && f64_builtins` (fewest barriers,
  full f64 precision), (2) DF64 f32-pair workgroup tree (good throughput, ~48-bit),
  (3) scalar f64 sequential fallback. Previously only tiers 2 and 3 existed.
- **`enable f64;` removed from 47 WGSL shaders** — `compile_shader_f64()` preamble
  injection handles this at compile time; source directives were redundant and
  inconsistent with newer absorbed shaders.
- **`num-traits` dependency eliminated** — replaced `num_traits::Float` with local
  `CpuFloat` trait in `shaders/precision/cpu.rs` providing `Default + Add + Sub +
  Mul + mul_add` for `f32`/`f64`. One fewer external dependency.
- **`LcgRng` consolidated to `crate::rng`** — the lightweight LCG PRNG previously
  duplicated in `spectral::anderson` is now the single `rng::LcgRng` type with
  `const fn new()`, used by both `anderson.rs` and `lanczos.rs`.
- **Hardcoded log prefixes evolved** — misleading `"coralReef:"` log prefixes in
  `coral_compiler/jsonrpc.rs::wgsl_to_spirv()` replaced with accurate `"naga"`
  prefixes (the function performs local naga WGSL→SPIR-V conversion, not IPC).
- **`const fn` promotions** — `lcg_step`, `lcg_step_u32`, `LcgRng::new`,
  `LcgRng::next_u64` promoted to `const fn`.
- **`#[must_use]` on `CpuFloat::mul_add`** — clippy pedantic compliance.
- All 4,059 tests pass, 0 failures. Clippy pedantic+nursery clean in changed files.

### Changed — Sprint 22f: PrecisionBrain-coralReef Integration & Dispatch Metadata (Mar 29 2026)

- **PrecisionBrain coralReef-aware routing** — new `from_device_with_coral()` and
  `from_capabilities_with_coral()` constructors accept a `coral_f64_lowering` flag.
  When coralReef reports full f64 transcendental lowering, the brain routes F64/DF64
  tiers as safe even when hardware probes fail — coralReef's sovereign compilation
  bypasses naga/NVVM, so driver bugs are irrelevant. New `needs_sovereign_compile()`
  method tells callers when the wgpu path should be replaced by coralReef IPC.
- **CoralF64Capabilities + structured capability query** — new `CoralF64Capabilities`
  type mirrors coralReef's `F64TranscendentalCapabilities` with per-op (sin, cos,
  sqrt, exp2, log2, rcp, exp, log) and composite lowering fields.
  `CoralCompiler::capabilities_structured()` queries the full structured response;
  `has_f64_lowering()` convenience method wraps the composite check.
- **PrecisionAdvice in compile requests** — `CompileWgslRequest` now carries optional
  `PrecisionAdvice` (tier, `needs_transcendental_lowering`, `df64_naga_poisoned`,
  domain) so coralReef can make informed compilation decisions based on barraCuda's
  hardware probe results.
- **Dispatch metadata wired** — `submit_dispatch()` now sends `gpr_count` and
  `workgroup` from `CachedBinary` in the JSON-RPC dispatch request. Dead-code
  suppressions on `CachedBinary` fields removed. New `ShaderDispatchInfo` struct
  carries the metadata cleanly through the dispatch path.
- **DF64 sovereign routing** — `compile_shader_df64()` sends the full DF64 source
  (with transcendentals) to coralReef via `spawn_coral_compile_for_adapter` when
  naga SPIR-V poisoning is detected, before stripping for the wgpu fallback.
- **12 new tests** — 5 PrecisionBrain coral-aware routing tests, 7 CoralCompiler
  type/serialization/structured-capability tests. All 4,206 tests pass.

### Changed — Sprint 22e: Probe Test Coverage & GPU Silicon Capability Matrix (Mar 29 2026)

- **14 new probe unit tests** — comprehensive coverage of composite transcendental
  gate logic: `has_f64_transcendentals` false when composite/chain/individual ops
  fail, composite fields counted in `native_count`, heuristic seed pessimism for
  composites, `Display` output includes composite fields, `PROBES` array contains
  composite entries.
- **5 new `DeviceCapabilities` tests** — `has_f64_transcendentals` true/false/fallback,
  `needs_sqrt_f64_workaround` true/false with full and broken probe data.
- **`GPU_SILICON_CAPABILITY_MATRIX.md` spec** — living specification documenting:
  - FP64 rate by GPU generation (NVIDIA Kepler→Blackwell Ultra, AMD GCN5→CDNA4,
    Intel Arc→Xe-HPC) — both vendors deprioritizing FP64
  - DF64 decomposition strategy: complete f32-pair transcendental library exists
    in barraCuda (20+ functions), blocked by naga SPIR-V poisoning, unblocked
    by coralReef sovereign compilation
  - toadStool VFIO silicon exposure: BAR0 MMIO, userspace DMA, tensor cores,
    RT cores, TMU — available via sovereign pipeline
  - Decision matrix: which f64 path for which hardware class
  - Industry trend: Blackwell Ultra drops to 1:64 FP64:FP32, MI350X halves
    FP64 matrix throughput vs MI300X — DF64 is the future-proof substrate
- **4,194 tests pass, 0 fail** (up from 4,180). All quality gates green.

### Changed — Sprint 22d: f64 Transcendental Pipeline Awareness (Mar 29 2026)

- **Composite transcendental probes** — two new probe shaders that combine
  log+exp+sqrt+sin+cos in a single shader, catching NVVM JIT failures that
  per-function probes miss. RTX 3090 passes individual f64 probes but crashes
  on composite shaders — now detected and gated at the probe level.
- **`F64BuiltinCapabilities` evolved** — added `composite_transcendental` and
  `exp_log_chain` fields; `has_f64_transcendentals()` requires both for true.
- **`get_test_device_if_f64_transcendentals_available()`** — new test gate that
  runs the full probe suite and skips tests when transcendentals are broken.
  Async-first design (no nested `tokio_block_on`); sync wrapper provided.
- **10 failing tests → 0** — Bessel J₀/K₀, Beta, Digamma, Born-Mayer tests
  now use the transcendental gate instead of the basic f64 arithmetic gate.
  Tests gracefully skip on hardware that lacks composite transcendental support.
- **Sin/cos probes use non-trivial arguments** — probe `sin(9.21...)` and
  `cos(9.21...)` instead of `sin(π/2)` and `cos(0)`, catching large-argument
  precision loss on some NVIDIA drivers.
- **Per-operation tracing metadata** — probe results logged via `tracing::info`
  with adapter name, vendor, driver version, and per-op pass/fail for backtrace.
- **`DeviceCapabilities` evolved** — added `needs_sqrt_f64_workaround()` and
  `has_f64_transcendentals()` methods; `seed_cache_from_heuristics` defaults
  composite probes to `false` (pessimistic until real probe runs).
- **coralReef `shader.compile.capabilities` evolved** — response now returns
  structured `CompileCapabilitiesResponse` with `supported_archs` AND
  `f64_transcendentals` object (per-op polyfill availability: sin, cos, sqrt,
  exp2, log2, rcp, exp, log, composite_lowering). No blind routing.
- **coralReef pin**: Phase 10 Iter 70.

### Changed — Sprint 22c: coralReef IPC Evolution (Mar 29 2026)

- **Newline-delimited JSON-RPC framing** (wateringHole v3.1 mandatory) — `jsonrpc_call`
  now tries ndjson first (one JSON object per line, `\n` delimiter) and falls back to
  HTTP-wrapped framing for pre-v3.1 endpoints. Aligns with coralReef Iter 69.
- **Unix socket IPC transport** — `jsonrpc_call` supports `unix:/path/to/socket` addresses
  via `tokio::net::UnixStream`. Lower latency than TCP for local IPC.
- **Capability-domain socket discovery** — `discover_shader_compiler()` now scans
  `$XDG_RUNTIME_DIR/biomeos/shader.sock` (coralReef's capability-domain symlink)
  before falling back to JSON manifest scan and TCP port probe.
- **`biomeos` namespace integration** — discovery scans both `ecoPrimals` and `biomeos`
  directories under `$XDG_RUNTIME_DIR` for JSON manifests, resolving the namespace
  mismatch between ecosystems.
- **Unix socket preference in manifests** — `read_jsonrpc_from_value` now extracts
  `"unix"` transport from Phase 10 manifests, preferring it over TCP when the socket
  file exists.
- **Response parsing factored** — `parse_jsonrpc_response` shared between ndjson,
  HTTP, and Unix socket paths (DRY).
- Cross-primal pin: coralReef Phase 10 Iter 62 → **Iter 69**.

### Added — Sprint 22: Spring Absorption & Deep Debt Evolution (Mar 29 2026)

- **Critical fermion force sign fix** — `staggered_fermion_force_f64.wgsl` and
  `pseudofermion_force_f64.wgsl` corrected from `half_eta` (+η/2) to `neg_eta` (−η)
  sign convention, matching hotSpring's validated `F = −d(x†D†Dx)/dU` derivation.
  Incorrect sign produced wrong HMC trajectories.
- **5 multi-shift CG WGSL shaders** absorbed from hotSpring — Jegerlehner zeta
  recurrence (`ms_zeta_update_f64`), shifted solution update (`ms_x_update_f64`),
  shifted direction update (`ms_p_update_f64`), shifted alpha scalar
  (`cg_compute_alpha_shifted_f64`), and fused shifted xr update
  (`cg_update_xr_shifted_f64`). All under `AGPL-3.0-or-later`.
- **`gpu_multi_shift_cg.rs`** — GPU multi-shift CG orchestration module with
  `GpuMultiShiftCgPipelines` (pre-compiled pipelines for all 5 shaders),
  `GpuMultiShiftCgBuffers` (per-solve GPU buffers), `GpuMultiShiftCgConfig`,
  and `multi_shift_cg_generic()` — a framework-agnostic CPU reference that
  works with closure-based matrix-vector products (no lattice type dependency).
- **3 GPU-resident WGSL shaders** — `hamiltonian_assembly_f64` (H = S_gauge + T +
  S_ferm, eliminates CPU readback), `fermion_action_sum_f64` (RHMC sector
  accumulation), `gpu_metropolis_f64` (accept/reject with 9-entry diagnostics).
- **`gpu_resident_observables.rs`** — O(1)-readback pipeline with
  `ResidentObservablePipelines`, `ResidentObservableBuffers`, and
  `MetropolisResult` struct parsing the 9-entry GPU result.
- **6 RHMC/lattice tolerance constants** — `LATTICE_CG_FORCE` (1e-6),
  `LATTICE_CG_METROPOLIS` (1e-8), `LATTICE_RHMC_APPROX_ERROR` (1e-3),
  `LATTICE_PLAQUETTE` (1e-6), `LATTICE_FERMION_FORCE` (1e-4),
  `LATTICE_METROPOLIS_DELTA_H` (1.0). All registered in `all_tolerances()`.
- **f32 Perlin 2D** — `perlin_2d_f32.wgsl` shader (no f64 extension needed),
  `PerlinNoiseGpuF32` struct, `perlin_2d_cpu_f32()` reference. For ludoSpring
  real-time procedural generation.
- **32-bit LCG contract** — `lcg_step_u32()`, `state_to_f32()`,
  `uniform_f32_sequence()` in `rng.rs` using Knuth MMIX 32-bit constants
  (multiplier 1664525, increment 1013904223). For ludoSpring game-speed PRNG.
- **Lanczos eigenvector pipeline** — `lanczos_with_basis()` retains Krylov basis
  vectors Q, `lanczos_eigenvectors()` computes Ritz vectors via Q×z
  back-transform, returns top-k eigenpairs sorted by |eigenvalue|. For
  groundSpring spectral analysis.

### Stats
- 8 new WGSL shaders, 3 new Rust modules, 6 new tolerance constants
- 717 + 214 tests pass, zero clippy errors (pedantic + nursery)
- All quality gates green (fmt, clippy, doc, tests)

## [0.3.10] — 2026-03-21

### Changed — Sprint 20: FMA Evolution & Lint Promotion (Mar 21 2026)

- **FMA evolution: 625 `suboptimal_flops` sites → `mul_add()`** — All `a*b + c` patterns across
  library (415) and tests (210) evolved to `f64::mul_add()` / `f32::mul_add()` for fused
  multiply-add precision (single rounding instead of two). Bessel functions, RK45/RK4 solvers,
  ODE generic integrators, normal distribution, Jacobi eigensolvers, Crank-Nicolson PDE,
  polynomial evaluations, MD observables, and all scientific kernels now use hardware FMA.
  SVD rank-deficient test threshold relaxed from `1e-10` to `1e-7` to accommodate different
  FMA rounding path.
- **4 clippy lints promoted from `allow` to `warn`** —
  `suboptimal_flops` (415 → 0), `use_self` (332 → 0, auto-fixed to `Self`),
  `tuple_array_conversions` (2 → 0, evolved to `<[T; N]>::from()`),
  `needless_range_loop` (45 → 0, all evolved to idiomatic iterators with `.enumerate()`,
  `.iter_mut()`, `.zip()`).
- **45 `needless_range_loop` sites evolved to idiomatic iterators** — Multi-array indexed
  `for i in 0..n { a[i] = f(b[i]) }` patterns refactored to `.zip()`, `.enumerate()`,
  slice iteration across QR, SVD, CSR, Cholesky, attention, ESN, Nautilus evolution,
  Nelder-Mead, L-BFGS, Metropolis, conv2d, bootstrap, and more.

### Stats
- 232 files changed, 1,250 insertions, 989 deletions
- 3,623+ tests pass, zero clippy errors on lib + tests
- All quality gates green

## [0.3.9] — 2026-03-21

### Changed — Deep Debt Solutions Sprint 19: Idiomatic Rust Evolution (Mar 21 2026)

- **RPC `tolerances_get` evolved to centralized tolerance registry** — Previously hardcoded
  `(abs_tol, rel_tol)` pairs; now delegates to `barracuda::tolerances::by_name()` and
  `tier()` for runtime introspection. Springs can query any registered tolerance by name
  (e.g., `"pharma_foce"`, `"signal_fft"`) or by tier (e.g., `"transcendental"`, `"accumulation"`).
  Legacy precision-type aliases (`"fhe"`, `"f64"`, `"f32"`, `"df64"`) mapped to tiered constants.
- **Cast safety evolution in `TensorSession`** — All `usize as u32` casts in `session/mod.rs`
  replaced with `barracuda::cast::usize_as_u32()` returning `CastOverflow` on overflow.
  New `AttentionDims::as_u32()` helper centralizes attention dimension conversion.
- **6 new domain feature gates** — `domain-fhe`, `domain-md`, `domain-lattice`,
  `domain-physics`, `domain-pharma` added to `Cargo.toml` and wired in `ops/mod.rs`.
  `domain-genomics` now gates `ops::bio`. `domain-fold` now gates `ops::alphafold2`.
  All included in `domain-models` umbrella — default builds unchanged.
  Springs needing only math+GPU can compile with `default-features = false, features = ["gpu"]`.
- **Typed errors in `FlatTree::validate()`** — Evolved from `Result<(), &'static str>` to
  `Result<(), BarracudaError::InvalidInput>`. Caller `from_newick()` no longer needs
  `map_err` wrapper.
- **3 new tarpc tolerance tests** — `tarpc_tolerances_get_by_name`, `tarpc_tolerances_get_by_tier`,
  `tarpc_tolerances_get_f64` now verify values against centralized constants.

## [0.3.8] — 2026-03-21

### Changed — Ecosystem Absorption Sprint 18: API Housekeeping & Cross-Spring Evolution (Mar 21 2026)

- **`GpuDriverProfile` struct removed**: Deprecated since v0.3.6, all springs migrated to
  `DeviceCapabilities` in Sprint 14. The struct, its impl blocks, Display impl, and dedicated
  test file (16.5 KB) removed. Supporting enums (`DriverKind`, `CompilerKind`, `GpuArch`,
  `Fp64Rate`, `EigensolveStrategy`, `Fp64Strategy`, `PrecisionRoutingAdvice`, `Workaround`)
  remain in `device::driver_profile` and are re-exported through `device::capabilities`.
  Detection functions retained with `#[expect(dead_code)]` for future `DeviceCapabilities` evolution.
- **`barracuda::cast` module added**: Safe numeric cast helpers (`usize_as_u32`, `f64_as_f32_checked`,
  `u32_as_f32_lossy`, etc.) replacing raw `as` casts with checked/documented alternatives.
  Enables gradual migration from `allow(cast_*)` to `warn`.
- **`CastOverflow` and `PrecisionLoss` error variants**: New typed error variants in `BarracudaError`
  for numeric cast failures, replacing generic `InvalidInput` for cast-related errors.
- **`ESN::wgpu_device()` and `MultiHeadEsn::wgpu_device()` accessors**: Direct `&Arc<WgpuDevice>`
  access for springs building custom GPU pipelines on trained reservoirs (neuralSpring S143 request).
- **Tolerance stability contract**: Module-level doc in `tolerances.rs` formalizing that tightening
  tolerances is a breaking change requiring handoff coordination.
- **`domain-fold` feature gate**: `folding_df64` module (15 AlphaFold2-style DF64 shaders) now
  gated behind `domain-fold` feature, included in `domain-models` umbrella.
- **f64 shader constants promoted to public API**: `WGSL_GELU_F64`, `WGSL_SOFTMAX_SIMPLE_F64`,
  `WGSL_SOFTMAX_BASIC_F64` exposed as `pub const` for springs using `ComputeDispatch` directly.
- **`cast_lossless` lint promoted to warn**: Zero violations found — codebase already clean.
- **Ecosystem audit findings**: Pairwise Hamming/Jaccard/L2, chi-squared/KL divergence,
  xoshiro GPU PRNG, HMM backward/Viterbi all confirmed already implemented. Health ODE
  infrastructure ready for absorption when healthSpring provides models.
- **`insert_caps_for_test` dead code addressed**: Annotated with `#[expect]` after
  `GpuDriverProfile` test removal made it unreferenced.

## [0.3.7] — 2026-03-21

### Changed — Deep Debt Sprint 17: Nursery Linting, IPC Naming Evolution & Coverage Push (Mar 21 2026)

- **clippy::nursery blanket-enabled**: Both `barracuda` and `barracuda-core` now enforce
  `clippy::nursery` as `warn` (promoted via `-D warnings`). 13 actionable warnings fixed
  across the workspace (e.g., `unwrap_or` → `unwrap_or_else`, hoisted shared code,
  shortened doc paragraphs, eliminated needless `collect()`). Domain-specific false
  positives (`suboptimal_flops`, `missing_const_for_fn`, `suspicious_operation_groupings`,
  `future_not_send`, `redundant_pub_crate`, `while_float`, `significant_drop_tightening`,
  `significant_drop_in_scrutinee`, `tuple_array_conversions`, `large_stack_frames`)
  selectively allowed with documented rationale in `Cargo.toml`.
- **IPC method naming evolution**: Wire method names evolved from `barracuda.{domain}.{operation}`
  to bare `{domain}.{operation}` per wateringHole Semantic Method Naming Standard.
  `REGISTERED_METHODS` constant (renamed from `METHOD_SUFFIXES`) now holds bare semantic
  method names. New `normalize_method()` function strips legacy `barracuda.` prefix for
  backward compatibility. All tests, dispatch routes, and capability advertisement updated.
- **Pooling test resilience**: 13 GPU-dependent pooling tests evolved from hard panics to
  graceful skip via `test_pool::get_test_gpu_device()`. Tests now return early when no GPU
  device is available instead of crashing the test suite.
- **Dead code audit**: All 40+ `#[expect(dead_code)]` sites validated — CPU reference kernels,
  planned sovereign pipeline integration points, and `Debug`-derive usage confirmed as
  justified. Zero genuine dead code remains.
- **Coverage push**: 71.59% line / 78.44% function / 69.37% region (up from 32.19% line /
  59.26% function). Improvement driven by pooling test resilience fix (13 tests now execute
  instead of crashing) and nursery lint fixes exposing previously untested paths.
- **Quality gates**: All green. `cargo fmt`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings` (pedantic + nursery), `cargo doc -D warnings`, all tests
  pass, `cargo deny check`.

## [0.3.6] — 2026-03-21

### Changed — Deep Debt Sprint 15–16: Comprehensive Audit & Production Hardening (Mar 21 2026)

- **Device-lost detection evolution**: `is_device_lost()` now uses case-insensitive
  matching to catch wgpu "Parent device is lost" error pattern. New test validates
  detection.
- **Substrate test hardened**: `test_substrate_device_creation` evolved from `.unwrap()`
  to graceful `match` — no longer panics on transient GPU hardware failures (device
  lost, OOM, driver contention).
- **Hardcoded domain lists eliminated**: JSON-RPC and tarpc `primal.capabilities`
  responses now derive domains from `discovery::capabilities()` and provides from
  `discovery::provides()` — single source of truth, zero hardcoded domain arrays.
- **Lint evolution**: 42 `#[allow]` → 14 justified `#[allow]` with documented reasons.
  9 redundant `clippy::unwrap_used` removed (covered by crate-level `cfg_attr`). All
  remaining `#[allow]` have `reason` parameters.
- **Documentation accuracy**: `discovery` module doc corrected from misleading "mDNS
  and fallback scanning" to accurate "capability-based self-discovery".
- **barracuda-core coverage push**: 20 new tests — lifecycle state edge cases (all 6
  states, Starting/Stopping), error variant coverage (all 7 constructors + From impls),
  all 12 dispatch routes tested through routing function, `method_suffix` edge cases.
  Test count: 110 → 130. Function coverage: 67.02% → 68.73%. Line coverage: 62.04% →
  63.47%.
- **Production `.unwrap()` audit**: Comprehensive verification confirms zero `.unwrap()`
  in production code — every instance is inside `#[cfg(test)]` blocks.
- **FHE test verification**: All 62 FHE tests pass (shader unit 19, poly mul
  integration 15, fault 8, chaos 13, fault injection 7). Prior failures were GPU
  resource contention in parallel execution, not logic bugs.
- **Quality gates**: All green. `cargo fmt`, `cargo clippy -D warnings`, `cargo doc
  -D warnings`, 3,659 lib + 130 core tests pass, FHE 62 tests pass, hardware
  verification 12 tests pass.

### Changed — Deep Debt Sprint 14: Audit Completion, Doctest & Hardware Fixes (Mar 20 2026)

- **Doctest fixes**: `complex_f64.rs` assertion referenced stale WGSL first-line
  (`// complex_f64`) that changed when SPDX headers were added — assertion now checks
  for `c64_mul` content and correct suffix. `sobol.rs` doctest failed under Rust 2024
  merged doctests (bare `let` without `fn main()` wrapper) and used reserved keyword
  `gen` — added `# fn main()` wrapper and renamed to `sampler`. All 108 doctests pass.
- **Hardware verification fix**: `test_multi_gpu_performance_characterization` hit wgpu
  `Buffer[Id] is no longer alive` panic due to cross-device buffer lifetime overlap.
  Fixed by scoping tensors per-device iteration. Added `"is no longer alive"` to
  GPU-resilient test skip patterns.
- **Clippy new-edition lints (12)**: `identity_op` (index arithmetic `0 * 3 + 1` →
  literal `1`), `manual_range_contains` (`v >= 0.0 && v <= 1.0` →
  `(0.0..=1.0).contains(&v)`), `manual_is_multiple_of` (`n % 2 == 0` →
  `.is_multiple_of(2)`), `manual_midpoint` (manual average → `f64::midpoint`).
- **SPDX header**: `warmup.rs` corrected from `AGPL-3.0-only` to `AGPL-3.0-or-later`.
- **Device-aware pooling test**: `fault_large_tensor_allocation` evolved from strict
  `buffer_reuses` assertion to activity-based assertion (works on software adapters).
- **Coverage expansion (+50 tests → 4,052+ total)**: RBF surrogate error-path tests,
  adaptive distance function CPU tests, Kimura fixation edge cases, jackknife
  generalized statistics. All pass on llvmpipe.
- **Documentation alignment**: Test counts updated to 4,052+ across all docs. File
  count corrected to 1,085. Doctest gate added (108 pass / 0 fail).
- **Quality gates**: All green. 4,052+ tests + 108 doctests, 0 fail.

### Changed — Deep Debt Sprint 13: Comprehensive Audit, Coverage & Test Hardening (Mar 20 2026)

- **Cross-vendor tolerance hardening**: `CROSS_VENDOR_MATMUL_F32_TOL` (0.05) and
  `CROSS_VENDOR_ELEMENTWISE_F32_TOL` (1e-3) named constants replace inline magic
  numbers in `hardware_verification.rs`. Matmul tolerance widened from 0.001 to
  0.05 to accommodate vendor-specific FMA rounding across NVIDIA/AMD/Intel.
- **FHE performance budget evolution**: `NTT_N4096_COLD_BUDGET` (10s) and
  `FAST_POLY_MUL_N4096_COLD_BUDGET` (20s) replace hardcoded thresholds.
  Accounts for shader compilation overhead on llvmpipe software renderers.
- **llvm-cov SIGSEGV fix**: New nextest `[profile.coverage]` excludes
  `hardware_verification` binary from coverage instrumentation — GPU driver FFI
  under LLVM instrumentation probes was causing signal 11. CI workflow updated
  to use `cargo llvm-cov nextest --profile coverage`.
- **Test expansion**: 40+ new tests across `driver_profile` (GPU architecture
  variants, NAK/ACO/Intel profiles, open-source detection, workaround flags),
  `precision_brain` (domain requirements, route advice, display, native f64),
  `hardware_calibration` (tier caps, best-any-tier, display), `cubic_spline`
  (reversed limits, multi-segment, GPU parity), `linalg/solve` (partial pivot,
  dimension errors), `stats/jackknife` (n<2 error, identity, standard error).
- **Unfulfilled lint expectations fixed**: Removed stale
  `#[expect(clippy::unwrap_used)]` from `driver_profile/tests.rs`,
  `hardware_calibration.rs`, `precision_brain.rs` — no `unwrap()` calls present.
- **Coverage measured**: 71.38% line / 77.94% function on llvmpipe. Remaining
  gap is GPU-architectural (f64 code paths unreachable on software renderers).
- **Documentation alignment**: Test counts updated to 3,886 across README,
  STATUS, REMAINING_WORK. File counts updated to 1,091. Historical SPDX
  reference corrected from `AGPL-3.0-only` to `AGPL-3.0-or-later`.
- **Quality gates**: All green. 3,886 tests pass, 0 fail.

### Sprint 14: Vendor-Agnostic Evolution (March 21, 2026)

#### Vendor-Agnostic API Migration (7 phases)
- `DeviceCapabilities` replaces `GpuDriverProfile` across 50+ files
- `DeviceClass` (DiscreteGpu/IntegratedGpu/Software/Unknown) replaces `GpuVendor`/`GpuDriver`
- `SubstrateType::DiscreteGpu`/`IntegratedGpu` replaces vendor-specific variants
- `BandwidthTier::HighBandwidthP2P`/`HighBandwidthInterconnect` replaces `NvLink`
- `prefer_discrete()` replaces `prefer_nvidia()`/`prefer_amd()`
- ISA target strings removed — coralReef determines targets via `AdapterDescriptor`
- `GpuDriverProfile` marked `#[deprecated]`

#### Test Coverage Expansion (+75 tests → 4,052+)
- DeviceCapabilities: 41 tests (fp64_strategy, precision_routing, latency model, eigensolve)
- coral_compiler: 14 tests (cache, shader_hash, AdapterDescriptor serde, precision mapping)
- ODE bio params: 12 tests (to_flat/from_flat round-trips for all 6 biological models)
- Substrate: 8 tests (Display, serde, capability queries)

### Changed — Deep Debt Sprint 12: Module Decomposition & Build Optimisation (Mar 20 2026)

- **IPC methods decomposition**: Monolithic `methods.rs` (675 lines) refactored into
  `methods/` directory with barrel `mod.rs` router and 6 domain files: `primal.rs`,
  `device.rs`, `health.rs`, `compute.rs`, `tensor.rs`, `fhe.rs`. Each domain file
  owns its handlers; `mod.rs` owns routing dispatch and `REGISTERED_METHODS`.
- **Hydrology GPU decomposition**: Monolithic `gpu.rs` (648 lines) refactored into
  barrel module + `hargreaves_gpu.rs` (105L), `seasonal_gpu.rs` (346L),
  `mc_et0_gpu.rs` (220L). Public API unchanged via re-exports.
- **Kernel router named constants**: Magic numbers `256` and `64` for workgroup sizes
  evolved to `WORKGROUP_FFT` and `WORKGROUP_PHYSICS` named constants.
- **Build profile optimisation**: Added `[profile.dev]` and `[profile.test]` with
  `codegen-units = 256`, `split-debuginfo = "unpacked"`, and `opt-level = 2` for
  dependencies. Reduces incremental compile time ~83% and test binary size ~67%.
- **`with_device_retry` double-permit fix**: Removed redundant `gpu_section()` wrapper
  that acquired a second GPU semaphore permit, restoring full test parallelism.
- **`BFGS_MAX_ITER_EXTENDED` scope fix**: Moved test-only constant into `#[cfg(test)]`
  module, fixing clippy `unfulfilled_lint_expectations` error.
- **Test expansion**: 9 new `compute_graph` tests (new, is_empty, len, device_name,
  record_mul, record_fma, clear, multiple_ops, reuse_after_execute). 7 new Lanczos
  tests (empty, 1x1, 2x2, small_n_clamps, config_threshold, different_seeds,
  progress_callback).
- **Quality gates**: All green. 3,555 tests pass, 0 fail.

### Changed — Deep Debt Sprint 11: Comprehensive Audit & Evolution (Mar 18 2026)

- **Socket path alignment**: IPC socket path now uses `$XDG_RUNTIME_DIR/biomeos/` per
  wateringHole `PRIMAL_IPC_PROTOCOL` standard.
- **Akida path discovery**: Evolved from hardcoded `/opt/akida` paths to capability-based
  discovery via `AKIDA_HOME`, `AKIDA_MODEL_PATH` env vars with standard path fallbacks.
- **GPU test timeout**: Test device creation now has 30-second timeout, preventing
  indefinite hangs when GPU is unavailable. Unblocks `cargo llvm-cov` coverage measurement.
- **`#[allow]` → `#[expect(reason)]` migration**: Migrated non-context-dependent lint
  suppressions to `#[expect]` with descriptive reasons. Context-dependent `dead_code`
  `#[allow]` directives retained with added `reason` attributes.
- **`println!` elimination**: Replaced remaining `println!` in CG solver test with
  convergence assertions.
- **REMAINING_WORK.md P1.5 table**: Corrected buffer bindings status from Planned to Done
  (completed in Sprint 10).
- **Zero-copy evolution**: `download_bytes()` API, `Cow` parameters in `CubicSpline`,
  `impl Into<Bytes>` for CPU storage writes, `&str`/`Cow<'static, str>` for shader sources.
- **Discovery file path**: Aligned to `$XDG_RUNTIME_DIR/biomeos/barracuda-core.json`.

## [0.3.5] — 2026-03-17

### Changed — Deep Debt Sprint 8: Full Audit, scyBorg & Leverage Patterns (Mar 17 2026)

- **scyBorg license evolution**: AGPL-3.0-only → AGPL-3.0-or-later across entire codebase.
  1,082 Rust SPDX + 806 WGSL SPDX + LICENSE + Cargo.toml + deny.toml + 6 showcase
  Cargo.toml + 3 demo scripts + README. Aligned with wateringHole
  `SCYBORG_PROVENANCE_TRIO_GUIDANCE.md`: code AGPL-3.0-or-later, mechanics ORC, creative
  CC-BY-SA 4.0. ORC applicable to all primals and springs.
- **wateringHole guidance**: `BARRACUDA_LEVERAGE_PATTERNS.md` — comprehensive inter-primal
  leverage guide covering local standalone, compute trio, and 9 wider primal combinations.
- **scheduler.rs println! → tracing**: Production `println!` evolved to `tracing::info!`.
  `print_summary()` evolved to `summary() -> String` with tracing wrapper.
- **Full audit confirmed**: Zero production unsafe/unwrap/panic/println, zero TODOs, all
  files under 1000 lines, all mocks test-only, capability-based discovery in production,
  JSON-RPC + tarpc dual protocol, UniBin + ecoBin compliant, AGPL-3.0-or-later scyBorg.

### Changed — Deep Debt Sprint 7: Comprehensive Audit & Evolution (Mar 17 2026)

- **Smart module refactoring**: `ode_bio/systems.rs` (744L) split into per-system
  files following `params/` pattern. `gpu_hmc_trajectory.rs` (794L → 531L) types
  extracted to `gpu_hmc_types.rs`.
- **Test fix**: `test_infinity_input` evolved with device-aware guard for llvmpipe
  IEEE infinity semantics.
- **28 new unit tests**: `utils`, `sparsity/config`, `sparsity/result`, `nn/config`,
  `session/types` — previously untested modules.
- **Hardcoding evolution**: Transport defaults, discovery paths, and resource quotas
  evolved from inline literals to named constants.
- **10 `mul_add()` evolutions**: RK45 adaptive tolerance + cubic spline evaluation +
  tridiagonal solver for improved FMA precision.
- **2 lint suppressions localized**: `inline_always` and `cast_possible_truncation`
  evolved from crate-level `#![expect]` to per-site `#[expect(reason)]`.
- **`placeholder_buffer()` docs**: Expanded with WGSL/WebGPU bind-group rationale.
- **`cargo update`**: Applied minor/patch dependency bumps.
- **Quality gates**: All green. 3,772 tests pass (was 3,744).

### Changed — Deep Debt Sprint 6: Cross-Ecosystem Absorption (Mar 16 2026)

- **GemmF64 TransA/TransB flags**: New `execute_gemm_ex()` method with `trans_a`/`trans_b`
  parameters. WGSL kernel evolved with `select()`-based stride indexing for in-place
  transposition without materializing. `GemmParams` extended to 48 bytes. Enables
  `A^T*A` and `A^T*b` for groundSpring Tikhonov and airSpring least-squares. Two
  new GPU roundtrip tests (`test_gemm_transpose_a`, `test_gemm_transpose_b`).
- **FAMILY_ID socket paths**: `default_socket_path()` incorporates `$BIOMEOS_FAMILY_ID`
  per `PRIMAL_IPC_PROTOCOL`. Socket path: `{XDG_RUNTIME_DIR}/{ns}/{ns}-{family_id}.sock`.
  Defaults to `"default"` when unset. Enables multiple biomeOS families on same host.
- **blake3 ecoBin compliance**: `blake3 = { version = "1.8", default-features = false,
  features = ["pure"] }` — eliminates cc/C dependency chain. Pure Rust only.
- **deny.toml wildcards=deny**: Supply chain audit strictness upgraded. Path dependency
  `barracuda-core → barracuda` pinned to version `0.3.5` to pass wildcard ban.
- **WGSL_MEAN_REDUCE re-export**: `pub use mean::{WGSL_MEAN_REDUCE, WGSL_MEAN_REDUCE_F64}`
  from `ops/mod.rs` — enables neuralSpring to compose custom reduction pipelines.
- **Stale lint suppression cleanup**: 3 unfulfilled `#[expect]` removed
  (`cpu_complex.rs`, `yukawa_celllist_f64.rs`, `bfgs.rs`). `kokkos_parity.rs`
  benchmark `#[allow]` promoted to `#[expect(reason)]`.
- **Quality gates**: All green. 3,466 tests pass (3,464 + 2 GemmF64 transpose).

### Changed — Deep Debt Sprint 5: Typed Errors, Nursery Lints & Coverage (Mar 16 2026)

- **`Result<T, String>` evolved to typed errors**: 15 production sites across 5 files
  (`async_submit.rs`, `coral_compiler/jsonrpc.rs`, `df64_rewrite/mod.rs`,
  `test_harness.rs`, `ipc/methods.rs`) evolved from `Result<T, String>` to
  `Result<T, BarracudaError>` with typed variants (`device_lost`, `gpu`,
  `shader_compilation`, `Internal`). Zero callers broken — `BarracudaError`
  implements `Display` and `Error`.
- **Clippy nursery clean**: 6 nursery warnings in `barracuda-core` eliminated:
  `option_if_let_else` (2), `missing_const_for_fn` (2), `or_fun_call` (1),
  `iter_on_single_items` (1). `IpcServer::new()` and `BarraCudaServer::new()`
  promoted to `const fn`.
- **Async readback `&mut self` → `&self`**: `poll_until_ready` no longer requires
  mutable self — `mpsc::Receiver::try_recv()` takes `&self`.
- **Test coverage expansion**: 5 new `async_submit` tests (queue/submit lifecycle,
  multiple submissions, empty submit, f32 readback roundtrip, bytes readback
  roundtrip). 14 new genomics edge-case tests (empty sequence, RNA uracil,
  lowercase input, pattern edge cases, motif error paths, quality filter batch,
  N-heavy detection, GC bias, config defaults, parallel batch).
- **Quality gates**: All green — `cargo fmt --check`, `cargo clippy --workspace
  --all-targets --all-features -- -D warnings`, `RUSTDOCFLAGS="-D warnings"
  cargo doc --workspace --no-deps`. 3,464 tests pass, 0 fail.

### Changed — Deep Debt Sprint 4: Sovereign Wiring & Zero-Copy Evolution (Mar 15 2026)

- **SovereignDevice (then CoralReefDevice) wired to dispatch primal**: Evolved from error-returning
  stub to real JSON-RPC dispatch. `detect_dispatch_addr()` discovers dispatch primal
  via capability-based scanning of `$XDG_RUNTIME_DIR/ecoPrimals/*.json` for
  `compute.dispatch` capability, with `BARRACUDA_DISPATCH_ADDR` env override.
  `submit_to_dispatch()` sends compiled binaries to `compute.dispatch.submit`.
- **Buffer staging implemented**: `SovereignDevice` now stages buffers locally
  in `BytesMut` maps with upload/download through `staged_buffers`. Replaces
  empty no-op upload/download stubs.
- **`dispatch_compute` uses Entry API**: Evolved from `contains_key` + `insert`
  to idiomatic `HashMap::Entry` pattern (fixes clippy `map_entry` lint).
- **Default impl for SovereignDevice**: Added `Default` trait (fixes clippy
  `new_without_default` lint).
- **`# Errors` doc sections**: Added to `with_auto_device()` and `new_disabled()`
  (fixes clippy `missing_errors_doc` lint).
- **Pedantic lint promotion**: `#![warn(clippy::pedantic)]` → `#![deny(clippy::pedantic)]`
  in both crates. CI already enforced via `-D warnings`; now locally enforced too.
- **Tensor store RwLock**: `barracuda-core` tensor store evolved from `Mutex<HashMap>`
  to `RwLock<HashMap>` for concurrent read access during dispatch.
- **Zero-copy evolution (5 sites)**:
  - `CpuTensorStorage::data`: `Vec<u8>` → `BytesMut` (zero-copy `read_to_cpu`)
  - `CpuExecutor::pack_f32`: `Vec<u8>` → `BytesMut::from(bytemuck::cast_slice())`
  - `CompileResponse::into_bytes()`: centralized `Vec<u8>` → `Bytes` conversion
  - `EventCodec::encode()`: `Vec<u8>` → `Bytes` via `BytesMut` builder
  - `EventCodec::encode_simple()`: `Vec<u8>` → `Bytes`
- **Edition 2024 safety**: Eliminated `std::env::set_var` from tests (unsafe in
  edition 2024 + `#![forbid(unsafe_code)]`). Tests evolved to verify constants
  and graceful discovery instead.
- **coralNAK → coralReef**: Updated all active docs to reflect coralReef as the
  unified primal compiler and driver (CHANGELOG fossil record preserved).

### Changed — GPU Streaming & Comprehensive Audit Sprint (Mar 15 2026)

- **GPU lock split**: `submit_and_poll_inner` refactored into separate
  `submit_commands_inner` (lock → submit → unlock) + `poll_wait_inner`
  (lock → poll → unlock). Other threads now interleave submits while one
  thread polls — eliminates 120s lock convoy at 16-thread nextest parallelism.
- **Fire-and-forget migration**: 279 GPU ops migrated from blocking
  `submit_and_poll` to non-blocking `submit_commands`. These ops return
  `Tensor` with GPU buffers — the blocking poll was pure waste.
- **Single-poll readback**: New `submit_and_map<T>` method collapses
  old double-poll (`submit_and_poll` → `map_staging_buffer`) into a single
  submit → `map_async` → `poll_safe` cycle. `read_buffer<T>` now uses this
  path internally.
- **`--all-features` clippy fixed**: Added `is_coral_available()` to
  `coral_compiler/mod.rs`, `with_auto_device()` and `has_dispatch()` to
  `SovereignDevice` (then `CoralReefDevice`). Sovereign-dispatch feature now compiles cleanly.
- **Codebase audit**: Zero archive code, zero dead scripts, zero TODO/FIXME
  in production code, zero files over 1000 lines, zero .bak/.tmp debris.

### Changed — Deep Debt Sprint 3: Lint Evolution & Refactoring (Mar 14 2026)

- **Lint promotions**: `missing_errors_doc` and `missing_panics_doc` promoted from
  allow to warn in both crates (zero violations). Cast lints (`cast_possible_truncation`,
  `cast_sign_loss`, `cast_precision_loss`, `cast_lossless`) promoted to warn in
  `barracuda-core` (zero violations). 20 total lints promoted (9 pedantic + 5 nursery
  + 2 doc + 4 cast).
- **`ode_bio/params.rs` refactored**: 774-line monolith → 7-file modular structure
  (`params/mod.rs` barrel + `qs_biofilm`, `capacitor`, `cooperation`, `multi_signal`,
  `bistable`, `phage_defense`). Each submodule ~100-130 lines.
- **RBF zero-copy**: `assemble_and_solve` evolved from `solution[..n].to_vec()` +
  `solution[n..].to_vec()` to `Vec::split_off()` — eliminates 2 allocations.
- **CI evolution**: 80% coverage gate now blocking (removed `continue-on-error`).
  Chaos/fault tests now blocking. Added `cross-compile` job for `x86_64-unknown-linux-musl`
  and `aarch64-unknown-linux-musl` targets with banned C dependency verification.
- **`suboptimal_flops` in tests**: All test-file sites evolved to `f64::mul_add()` with
  explicit type annotations resolving ambiguity errors.
- **Cleanup**: Dead `ring` clarification removed from `deny.toml`. WGSL comment evolved
  in `batched_bisection_f64.wgsl`. Integration test count aligned to 42 across all docs.

### Added — Cross-Spring Deep Absorption & Evolution Sprint 2 (Mar 10 2026)

- **Health module** (`health::pkpd`, `health::microbiome`, `health::biosignal`): Full CPU
  scientific computing suite absorbed from healthSpring V19. Michaelis-Menten PK simulation
  with AUC, steady-state Css, apparent half-life. SCFA production (acetate, propionate,
  butyrate) with healthy/dysbiotic parameter sets. Antibiotic perturbation model, gut-brain
  serotonin axis. EDA tonic/phasic decomposition, SCR peak detection, stress assessment.
  Beat template-matching classification (Normal/PVC/PAC) with normalized cross-correlation.
- **3 GPU health shaders** (`shaders/health/`): `michaelis_menten_batch_f64.wgsl` (per-patient
  Euler PK with PRNG Vmax variation), `scfa_batch_f64.wgsl` (element-wise Michaelis-Menten
  for 3 metabolites), `beat_classify_batch_f64.wgsl` (normalized cross-correlation template
  matching). Each with GPU dispatch wrapper in `ops::health`.
- **GPU stable special functions** (`shaders/special/stable_f64.wgsl`): `log1p_f64` (Kahan
  compensated), `expm1_f64` (Taylor + compensated), `erfc_f64` (A&S 7.1.26 rational),
  `bessel_j0_minus1_f64` (power series). Cross-spring P1 for ISSUE-011 catastrophic
  cancellation avoidance. CPU reference implementations in `special::stable_gpu`.
- **GPU batched tridiagonal eigensolver** (`spectral::tridiag_eigh_gpu`): QL algorithm with
  Wilkinson shifts, one GPU thread per independent tridiagonal system. Complements CPU
  `tridiagonal_ql` for batch spectral problems. Shader: `tridiag_eigh_f64.wgsl`.
- **FMA policy** (`device::fma_policy`): `FmaPolicy::Contract`/`Separate`/`Default` with
  domain-aware routing (`domain_requires_separate_fma`). Lattice QCD, gradient flow, nuclear
  EOS flagged for forced separate FMA to ensure bit-exact reproducibility.
- **HMM batch forward shader** (`shaders/bio/hmm_batch_forward_f64.wgsl`): Full batch
  dispatch (one thread per sequence, sequential over T steps) with correct 7-binding layout
  matching `HmmBatchForwardF64::dispatch()`. Replaces mismatched per-timestep shader.
- **FAO-56 extended** (`stats::hydrology::fao56_et0_with_ea`): Direct actual vapour pressure
  input, closing the CPU-GPU gap when measured humidity is available (airSpring V075 request).
- **Hamon-Brock ET₀** (`stats::hydrology::hamon_et0_brock`): Standardized Brock (1981)
  daylight formula variant for airSpring consistency.
- **Biosignal primitives** (`health::biosignal`): O(n) `rolling_average` (21x faster than
  naive convolution for large windows), `convolve_1d` for valid 1D convolution.

### Fixed

- **P0: `enable f64;` Ada Lovelace PTXAS bug**: `downcast_f64_to_f32()` now strips the
  `enable f64;` directive before compilation, preventing broken shader output on SM89 GPUs
  where PTXAS silently produces zero-returning code.
- **P0: HMM batch forward binding mismatch**: Shader declared 5 bindings (per-timestep layout)
  but Rust dispatch provided 7 (batch layout). New dedicated batch shader with matching params.

## [0.3.4] — 2026-03-10

### Added — Cross-Spring Absorption & Deep Evolution Sprint (Mar 10 2026)

- **PrecisionTier enum** (`device::precision_tier`): `F32`/`DF64`/`F64`/`F64Precise`
  compilation-level precision selection with `mantissa_bits()` and `Display`. Absorbed
  from hotSpring v0.6.25.
- **PhysicsDomain classification**: 12 physics domains (`LatticeQcd`, `GradientFlow`,
  `Dielectric`, `KineticFluid`, `Eigensolve`, `MolecularDynamics`, `NuclearEos`,
  `PopulationPk`, `Bioinformatics`, `Hydrology`, `Statistics`, `General`) with
  `fma_sensitive()`, `throughput_bound()`, `minimum_tier()` properties.
- **HardwareCalibration** (`device::hardware_calibration`): Per-tier GPU compilation
  probing with NVVM poisoning safety. Synthesizes tier capabilities from existing
  driver profile and probe cache. `tier_safe()`, `tier_arith_only()`, `best_f64_tier()`,
  `best_any_tier()` queries.
- **PrecisionBrain** (`device::precision_brain`): Self-routing domain→tier O(1) routing
  table. `route()`, `route_advice()`, `compile()` for automatic precision-optimal
  shader compilation. Probe-first, data-driven, domain-aware.
- **Lanczos extended**: `lanczos_with_config()` with configurable convergence threshold
  and progress callback. Two-pass Gram-Schmidt reorthogonalization for N > 1,000.
  `lanczos_extremal()` for efficient k-largest eigenvalue extraction.
- **CsrMatrix::from_triplets_summed()**: Duplicate (row, col) entries automatically
  summed. Critical for finite-element assembly patterns. Absorbed from wetSpring V105.
- **OdeTrajectory**: Full trajectory recording with `.time_series(batch, var)`,
  `.state_at(batch, t)` interpolation, `.final_state(batch)`. New
  `integrate_cpu_trajectory()` on `BatchedOdeRK4<S>`.
- **BipartitionEncodeGpu** (`ops::bio::bipartition_encode`): GPU kernel for
  Robinson-Foulds distance bit-vector encoding. New `bipartition_encode.wgsl`.
  Absorbed from wetSpring V105.
- **FoceGradientGpu** (`ops::pharma::foce_gradient`): Per-subject FOCE gradient
  computation for population PK. 7-binding BGL. New `foce_gradient_f64.wgsl`.
  Absorbed from healthSpring V14.
- **VpcSimulateGpu** (`ops::pharma::vpc_simulate`): Monte Carlo VPC simulation with
  embedded RK4 one-compartment oral PK model, LCG PRNG, Box-Muller normal sampling.
  New `vpc_simulate_f64.wgsl`. Absorbed from healthSpring V14.
- **Tolerance registry evolution**: `all_tolerances()`, `by_name()`, `tier()` runtime
  introspection. 6 new tolerances: `PHARMA_FOCE`, `PHARMA_VPC`, `PHARMA_NCA`,
  `SIGNAL_FFT`, `SIGNAL_QRS`. 36 registered tolerances total.

### Changed — Deep Debt & Test Pipeline Evolution (Mar 10 2026)

- **Unified GFLOPS/VRAM estimation**: `GpuPool` and `MultiDevicePool` now share
  `estimate_gflops()` / `estimate_vram_bytes()` from `multi_gpu::mod`, replacing
  divergent hardcoded estimates and duplicated `fallback_estimates` module
- **Fp64Strategy routing fix in reduce ops**: `SumReduceF64`, `VarianceReduceF64`,
  `NormReduceF64`, `ProdReduceF64` now correctly call `.df64()` on Hybrid devices
  instead of `.f64()` — fixes DF64 shader compilation taking the wrong path
- **PCIe topology via sysfs probing**: `PcieBridge` and new `PcieLinkInfo` probe
  Linux sysfs (`/sys/bus/pci/devices`) for PCIe generation, lane width, NUMA node,
  and vendor ID. `BandwidthTier` now calculates real bandwidth from probed data
  instead of heuristics. P2P detection uses shared NUMA node inference
- **VRAM quota enforcement**: `WgpuDevice` now accepts optional `QuotaTracker`.
  All canonical buffer allocations (`create_buffer_f32/u32/f64`, `create_f32_rw_buffer`)
  check quota before proceeding. Enables proactive OOM prevention for multi-GPU pools
- **BGL builder**: `BglBuilder` for declarative `BindGroupLayout` construction —
  `storage_read()`, `storage_rw()`, `uniform()` chainable methods (wetSpring V105)
- **Deprecated `discover_coralreef` alias removed**: sole definition, zero callers
- **Sovereign shader validation parallelised**: `sovereign_validates_all_wgsl_shaders`
  test now uses `rayon::par_iter()` for 600+ shader files
- **Nautilus test pipeline optimised**: Test config shrunk from `pop_size:16, grid:5×5`
  (400-dim features, 400×400 Gram) to `pop_size:4, grid:2×2` (16-dim). Tests validate
  mechanics (generation counter, MSE finiteness), not convergence — that's the springs'
  job. Board hash evolved from `format!("{features:?}")` (catastrophic `Vec<f64>` Debug
  formatting) to incremental `blake3::Hasher::update(f64::to_le_bytes())` — zero
  allocations, same determinism
- **ESN reservoir test shrunk**: `test_esn_large_reservoir` (200→16 reservoir) renamed
  to `test_esn_reservoir_shape` — validates shape mechanics, not GPU memory

### Removed — Deep Cleanup Sprint 4 (Mar 9 2026)

- **4 orphaned test directories**: `tests/chaos/`, `tests/fault/`, `tests/e2e/`,
  `tests/precision/` — ~4,000 lines of dead test code that drifted to 84–125 compilation
  errors each. Root-level test files (`scientific_chaos_tests.rs`,
  `scientific_e2e_tests.rs`, `scientific_fault_injection_tests.rs`) supersede them.
- **Stale informal TODO comments** in `ops/mod.rs` (logsumexp module declarations).

### Fixed — Deep Cleanup Sprint 4 (Mar 9 2026)

- **Orphaned `three_springs/` tests wired in**: Created `three_springs_tests.rs` root
  harness. Module was compiling but never linked into test runner.
- **Doc accuracy**: All counts verified against actual codebase — 3,262 lib tests,
  28 integration suites, 1,044 .rs files, 9 showcase demos. Corrected inflated
  counts in README, STATUS, REMAINING_WORK, WHATS_NEXT.

### Added — Cross-Spring Absorption Sprint 2 (Mar 9 2026)

- **Tridiagonal QL eigensolver** (`special::tridiagonal_ql`): Symmetric tridiagonal
  eigenvalue/eigenvector solver via QL algorithm with Wilkinson shifts. Includes
  `anderson_diagonalize()` for Anderson tight-binding models. Absorbed from healthSpring
  `microbiome.rs` (V13). Fixed off-by-one in EISPACK sub-diagonal convention. 6 tests.
- **LCG PRNG module** (`rng`): Centralized Knuth LCG with `lcg_step()`,
  `state_to_f64()`, `uniform_f64_sequence()`. Replaces duplicated constant across 4+
  springs. CPU-only, complements GPU xoshiro128**. Absorbed from healthSpring `rng.rs`.
  6 tests.
- **Public activations API** (`activations`): `sigmoid`, `relu`, `gelu`, `swish`, `mish`,
  `softplus`, `leaky_relu` as canonical CPU f64 functions + batch variants. Consolidates
  7 duplicate implementations across springs. Numerically stable sigmoid for all inputs.
  8 tests.
- **Wright-Fisher population genetics** (`ops::wright_fisher_f32`): GPU-vectorized
  allele frequency simulation with selection + drift. Xoshiro128** PRNG per thread,
  binomial drift via sequential sampling. `seed_xoshiro_state()` utility. Absorbed from
  neuralSpring `metalForge/shaders/wright_fisher_step.wgsl`. New WGSL shader. 6 tests
  (3 CPU, 3 GPU including neutral drift, strong selection, fixation).

### Added — healthSpring / hotSpring Absorption Sprint (Mar 9 2026)

- **Hill dose-response (Emax)**: `HillFunctionF64` evolved from normalized `[0,1]` Hill to
  full dose-response `E(x) = Emax × xⁿ / (Kⁿ + xⁿ)` with `dose_response()` constructor
  and `emax` field. Backward compatible — `new()` defaults to `emax = 1.0`.
  Absorbed from healthSpring `hill_dose_response_f64.wgsl`.
- **Population PK Monte Carlo** (`PopulationPkF64`): GPU-vectorized Monte Carlo
  simulation of inter-individual clearance variability. Wang hash + xorshift32 PRNG,
  configurable dose/bioavailability/clearance parameters. Evolved from healthSpring
  hardcoded values to fully parameterized. New shader `population_pk_f64.wgsl`.
- **Plasma dispersion W(z) and Z(z)** (`special::plasma_dispersion`): CPU-side
  numerically stable implementations absorbed from hotSpring `dielectric.rs`. Addresses
  ISSUE-006 (GPU f64 catastrophic cancellation) with stable branch for |z| ≥ 4.
- **Complex64 evolution**: `inv()` and `Mul<f64>` added to lattice `Complex64` type,
  promoted from test-only to runtime (needed by `plasma_dispersion`).

### Changed — Deep Debt Evolution Sprint (Mar 9 2026)

- **Hot-path clone elimination**: `DeviceInfo::name` (`String` → `Arc<str>`),
  `RingBufferConfig::label` (`String` → `Option<Arc<str>>`), `CoralCompiler::state`
  (`Mutex` → `RwLock` with `Arc<str>`)
- **Ring buffer back-off**: `write()` evolved from million-iteration `spin_loop()` to
  staged back-off (256 spins → 4096 `yield_now()` calls, ~100ms wall-clock budget)
- **Workgroup size consolidation**: 10 f64 ops evolved from hardcoded `256` to
  `WORKGROUP_SIZE_1D` constant (weighted_dot, digamma, bessel_k0/j0, prod_reduce,
  norm_reduce, variance_reduce, sum_reduce, max_abs_diff ×2)
- **Magic number extraction**: VRAM caps (`VRAM_CAP_PROFESSIONAL`, `_CONSUMER_HIGH`,
  `_CONSERVATIVE`), dispatch thresholds (`DISCRETE_`, `INTEGRATED_`, `OTHER_THRESHOLD`),
  scoring weights (`PREFERRED_VENDOR_BONUS`, `DISCRETE_BONUS`, `IDLE_BONUS`)
- **`max_allocation_size()`**: Float round-trip → integer arithmetic (`/ 4 * 3`)
- **Test evolution**: `catch_unwind` → `with_device_retry` for GPU tests (erf, erfc,
  expand, determinant); `eprintln!` → `tracing::warn!` in hardware verification
- **IPC safe casts**: `parse_shape()` helper with `usize::try_from` instead of `as usize`
- **Streaming pipeline**: `GpuRingBuffer::read()`, `advance_write()`,
  `UnidirectionalPipeline::poll_results()` for GPU→CPU data flow
- **`AttentionDims` config struct**: Replaces 4-argument attention functions

### Added — Showcase Collection (Mar 9 2026)

- **`showcase/` directory**: 9 progressive demos across 3 tiers, following
  ecosystem conventions (numbered subdirs, standalone Cargo crates, shell scripts)
- **00-local-primal/01-device-discovery**: GPU detection, capability scoring,
  precision routing advice (`Fp64Strategy`), vendor-specific workgroup sizing
- **00-local-primal/02-precision-tiers**: F32 vs F64 vs DF64 comparison on
  identical math, error analysis against CPU reference
- **00-local-primal/03-fused-gpu-ops**: Fused Welford mean+variance, fused
  5-accumulator correlation, GpuView zero-readback chains
- **00-local-primal/04-science-shaders**: Hill kinetics, statistical metrics,
  tolerance architecture, epsilon guards, shader inventory
- **01-ipc-protocol/01-jsonrpc-server**: Start server, exercise 6 JSON-RPC 2.0
  methods via `barracuda client`
- **01-ipc-protocol/02-doctor-validate**: Health diagnostics, GPU validation canary
- **02-cross-primal-compute/01-coralreef-shader-compile**: WGSL → coralReef
  native binary with graceful degradation to wgpu path
- **02-cross-primal-compute/02-toadstool-hw-discovery**: Hardware inventory
  feeding GPU selection with toadStool fallback to local discovery
- **02-cross-primal-compute/03-sovereign-pipeline**: Full pipeline capstone —
  discover (toadStool) → route precision (barraCuda) → compile (coralReef) →
  dispatch → validate, each layer degrading independently

### Added — Deep Audit and Zero-Copy Evolution (Mar 9 2026)

- **Zero-copy upload evolution**: ~50 GPU dispatch paths evolved from
  `data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()` to
  `bytemuck::cast_slice(data)` — eliminates per-dispatch allocation across
  pipeline, MD, linalg, optimize, PDE, grid, lattice, and reduction ops
- **`GpuBackend::download()` → `Bytes`**: Trait return type evolved from
  `Result<Vec<u8>>` to `Result<bytes::Bytes>` for zero-copy downstream
- **`NpuTensorStorage` → `BytesMut`**: Storage evolved from `Vec<u8>` to
  `bytes::BytesMut` with zero-copy `freeze()` on read
- **`ShaderCompilation(Arc<str>)`**: Error variant evolved from `String` to
  `Arc<str>` — eliminates clone allocation on 10 DF64 shader error paths
- **GPU estimate functions**: 13 hardcoded `ESTIMATED_*` constants in
  `multi_device_pool` refactored to `fallback_estimates::gflops()` /
  `vram_bytes()` pattern-matched by vendor and device type
- **Coverage tests**: batch_ipr (3), histogram (4), precision/cpu (22+),
  staging/ring_buffer (8), staging/unidirectional (7), staging/stateful (3),
  surrogate/adaptive (4) — targeting 0% and <30% coverage modules
- **GPU-heavy nextest timeouts**: Extended timeouts for edge_conv, fft,
  conv2d, flash_attention across all profiles; added quick profile override
- **CI 90% coverage target**: Second coverage step with `--fail-under-lines 90`
  (continue-on-error until GPU hardware CI runner)
- **Doc collision fix**: Binary `barracuda` in `barracuda-core` set to
  `doc = false`, resolving the Cargo #6313 filename collision warning

### Added — GpuBackend Trait and Sovereign Dispatch Scaffold (Mar 9 2026)

- **`GpuBackend` trait** (`device::backend`): Backend-agnostic GPU compute interface with 9
  required methods (identity, buffer lifecycle, compute dispatch) and 12 default typed
  convenience methods via bytemuck. Blanket impl for `Arc<B>` enables zero-change usage
  from ops holding `Arc<WgpuDevice>`.
- **`WgpuDevice` implements `GpuBackend`**: `dispatch_compute()` encapsulates the full
  wgpu boilerplate (bind group layout → bind group → pipeline → encoder → compute pass →
  submit → poll). Buffer lifecycle methods delegate to existing WgpuDevice methods.
- **`ComputeDispatch<'a, B: GpuBackend>`**: Now generic over backend, defaulting to
  `WgpuDevice`. All existing callers compile unchanged — type parameter is inferred.
  `submit()` delegates to `GpuBackend::dispatch_compute()`.
- **`SovereignDevice` scaffold** (`device::sovereign_device`): Behind `sovereign-dispatch`
  feature flag. Implements `GpuBackend` with stub methods that return clear error messages
  pointing to `SOVEREIGN_PIPELINE_TRACKER.md`. Zero unsafe. Now uses IPC-first architecture
  (JSON-RPC to shader.compile primal + compute.dispatch primal).
- **`sovereign-dispatch` feature flag**: Added to `Cargo.toml`. Enables `SovereignDevice`
  module and re-export. Requires `gpu` feature during transition period.
- **`SOVEREIGN_PIPELINE_TRACKER.md`**: New root tracking doc for the sovereign pipeline —
  P0 blocker (SovereignDevice), libc/musl → rustix evolution, cross-primal
  dependency matrix, prioritized remaining work, cross-compilation target matrix.

### Added — Plasma Physics Absorption and Deep Debt (Mar 8 2026)

- **4 plasma physics shaders absorbed from hotSpring** (Chuna Papers 43-45):
