# Changelog

All notable changes to barraCuda will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — Waves 109–156p (Aug 6 2026)

### Added
- **G65 Protocol Negotiation** (Wave 156p) — single-socket protocol selection per `PROTOCOL_NEGOTIATION_SPEC.md`. Clients send `PROTOCOLS: tarpc,jsonrpc\n`, server responds `PROTOCOL: tarpc\n`. Backward compatible: legacy clients that skip negotiation default to JSON-RPC. New modules: `ipc_protocol.rs` (IpcProtocol enum), `protocol_negotiation.rs` (wire types + selection + negotiate_client). `TransportStream::peek()` for non-consuming first-byte detection on Unix (MSG_PEEK) and TCP (native). `handle_tarpc_negotiated()` serves tarpc on the G65-negotiated stream. 4 integration tests (negotiate-jsonrpc, negotiate-tarpc-then-call, backward-compat-legacy, protocols.list-advertises-G65) + 17 unit tests. `protocols.list` now returns `negotiation.g65: true` with supported protocol list and endpoint.
### Fixed
- **182-file `cargo fmt` correction** (Wave 156l) — systematic line-length and indentation drift accumulated across the barracuda crate. All formatting now clean.
- **GPU buffer alignment panic** (Wave 156k) — `bytemuck::cast_slice` in `map_staging_buffer` and `submit_and_map` panicked with `TargetAlignmentGreaterAndInputNotAligned` when GPU mapped memory wasn't aligned to `T` (8-byte for f64). Root cause of 3 test failures across peak detection, velocity Verlet, and sparsity sampler. Fix: `aligned_copy_from_mapped<T>()` copies through byte slices into correctly-aligned `Vec<T>`.
- **13 double-gated `#[ignore]` tests promoted to active** (Wave 156k) — tests had both `#[ignore = "requires GPU hardware"]` AND `get_test_device_if_f64_gpu_available()` early-return. The `#[ignore]` was redundant, artificially hiding tests from CI. All pass on both real GPU and llvmpipe (via early return). Affected: `max_abs_diff_f64` (7), `spin_orbit_f64` (2), `pppm_gpu` (3), `boltzmann_sampling_f64` (1), `three_springs` edge case (1). Net: +13 active tests.

### Changed
- **G65 peek evolved from `libc` to `rustix`** (Wave 156p) — `TransportStream::peek()` for Unix sockets evolved from raw `libc::recv(MSG_PEEK)` with `#[allow(unsafe_code)]` to safe `rustix::net::recv(RecvFlags::PEEK)`. Eliminates all `unsafe` code in barracuda-core; `#![forbid(unsafe_code)]` restored (was briefly `deny` during initial G65 implementation). Aligns with nestGate's G65 reference pattern.
- **Dead `OdeFunction` type alias removed** — `Box<dyn Fn(f64, &[f64]) -> Vec<f64>>` type alias was orphaned after `RkIntegrator` methods evolved to `&impl Fn` generics. Removed from `rk_stage.rs` and `ops/mod.rs` re-export.
- **`mul_add` evolution** — 2 test helper functions in `rng.rs` evolved to use `mul_add` for FMA precision.
- **101 IPC methods** — `method.describe` + `device.video_codecs` brings total to 101.
- **Subgroup reduction entry point fix** (Wave 155n) — `sum_reduce_subgroup_f64.wgsl` had `fn main()` but Rust dispatches `"sum_reduce_f64"`. Pipeline creation silently failed on SM100+ (Blackwell), returning 0.0 for all scalar readbacks. Blocks hotSpring QCD production on biomeGate.
- **Diversity shader self-recursion fix** (Wave 155n) — inline `log_f64()` in `diversity_f64.wgsl` caused infinite recursion when `compile_shader_f64` rewrites `log()` → `log_f64()`. Removed inline definition; native `log()` with auto-injected polyfill is correct.
- **SU(3) gauge group disambiguation** (Wave 155n) — 6 docs that said "lattice QCD" without specifying gauge group now explicitly say "SU(3) lattice QCD". Code confirmed SU(3) throughout with zero SU(2) references.
- **MultiDevicePool wired into primal startup** — `device.pool` IPC method for multi-GPU pool management.
- **BTSP client-side handshake** (Wave 151b) — consumer-side ClientHello for bearDog strict mode. Two modes: bootstrap (local HMAC-SHA256 for authenticating TO bearDog) and general (delegated crypto via security provider for any BTSP-enforced peer). Integrated into compute.rs peer dispatch and CLI client.
- **Phase 2 transport abstraction** (Wave 143b) — `TransportListener` enum unifies UDS + TCP server-side bind/accept. `run_server` UDS path uses `bind_unix + serve_listener` directly. 5 `#[cfg(unix)]` gates removed.
- **LatencyModel enum dispatch** (Wave 141a) — `trait → enum` conversion eliminates `Box<dyn LatencyModel>` heap allocation on every shader compilation.
- **ODE integrator generics** (Wave 142b) — `&impl Fn` replaces `Box<dyn Fn>` for ODE function parameters, enabling unboxed closures.
- **Deep debt: safe `u32` casts** (Wave 142b) — `checked_u32()` / `shape_to_u32()` utilities for overflow-safe `usize → u32` GPU parameter conversion; 3 highest-risk sites migrated.
- **Visibility tightening** (Wave 142b) — 6 internal shader optimizer types/functions changed from `pub` to `pub(super)`.
- **Dead feature removal** (Wave 142b) — removed dead `parallel` feature from `Cargo.toml`.
- **Clone reduction** (Wave 141a) — eliminated unnecessary `Vec` and matrix clones in spectral stats, eigenvalue sort, IPC compute.
- **Function pointer evolution** (Wave 141a) — CPU binary ops use `fn(f32,f32)->f32` pointers instead of `Box<dyn Fn>`.
- **Hardcoding → capability-based** (Wave 141a–151b) — socket prefixes, method wire examples, doc references all evolved from primal names to capability-domain strings.
- **Cross-architecture adoption** (Wave 141a) — full `x86_64-pc-windows-gnu` cross-compile support; platform-agnostic transport with conditional Unix/TCP dispatch.
- **12-axis deep debt audit** — comprehensive codebase-wide audit (Wave 129): zero files >800L (max 783L), zero unsafe in production (1 wgpu passthrough in barracuda-spirv, unavoidable), zero TODO/FIXME/HACK, zero `Result<T,String>`, zero production println/eprintln, zero mocks in production, zero `#[allow(` (all `#[expect(`), all deps pure Rust (zero C bindings, blake3 `pure`), all 8 production `.expect()` are ownership-invariant RAII guards. Socket prefix docs enriched with role-based rationale (beardog/songbird are capability role prefixes, not primal identity bindings).
- **Clippy pedantic sweep** — 22 library warnings fixed (doc backticks, `#[must_use]`, wildcard import); barracuda-core gains 8 documented `#[expect()]` blocks covering 97 pedantic warnings with domain rationale (Wave 128)
- **GNU depot validated** — E2E fetch from golgi depot, BLAKE3 checksum verified, glibc binary runs on ironGate RTX 5070 (Wave 128)
- **MSRV raised to 1.92** (Edition 2024, let-chain modernization)
- **bincode → postcard** for binary serialization (RUSTSEC-2025-0141 resolved, format tag 2)
- **238 `suboptimal_flops` → `mul_add`** (fused multiply-add for numerical accuracy)
- **`transport.rs` (780L) → `transport/` module** (server.rs + connection.rs + dispatch.rs)
- **`transport_tests.rs` (858L) → `transport_tests/` module** (7 semantic test files, max 225L)
- **`println!()` → `tracing::info!()`** in library doc examples (~37 sites across 25 files)
- `.expect()` calls audited: 6 ownership-invariant sites annotated with `#[expect(clippy::expect_used)]`
- **LSTM zero-copy evolution** — `forward_into` + `GateBuffers` pre-allocated scratch; `forward_sequence` reuses buffers across all timesteps (Wave 120)
- **Sovereign-dispatch IPC fully wired** — `barracuda-core` feature passthrough (`sovereign-dispatch = ["barracuda/sovereign-dispatch"]`), `dispatch_capabilities` reports `gpu.sovereign_ipc`, `device.probe` sovereign-aware, `dispatch_submit_tensor_inner` routes through `SovereignDevice` when no local wgpu (Wave 120)
- **ironGate GPU operational** — RTX 5070 live via glibc local build (SHADER_F64 enabled, 14/9 f64 builtins native), systemd service override pointing to local release binary (Wave 120)

### Added
- **Quota-aware OOM migration** — `MultiDevicePool::execute_with_migration_quota()` carries `ResourceQuota` through migration loop, records OOM failures on tracker; `acquire_excluding` now skips OOM-flagged devices (Wave 124)
- **Multi-GPU OOM auto-migration** — `MultiDevicePool::execute_with_migration()` with device exclusion, configurable retry, and `WgpuDevice::set_oom()` signaling (Wave 119)
- **`linalg.batched_tridiag_eigh`** IPC method — batched tridiagonal symmetric eigendecomposition via QL with Wilkinson shifts (groundSpring Exp 012 absorption)
- **Genetics-layer prefix stripping** (0xEC mito-beacon v1, 0xED mito-beacon v2, 0xEE nuclear lineage) on all IPC accept loops (Wave 114)
- **`--bind-mode` / `PRIMAL_BIND_MODE`** CLI flag for launcher-controlled socket/TCP selection (Wave 109)
- **`sovereign-dispatch` feature passthrough** in `barracuda-core/Cargo.toml` — enables building the primal binary with sovereign IPC dispatch to coralReef peer (Wave 120)
- **`dispatch_via_sovereign()`** — IPC tensor dispatch routing through `SovereignDevice` when musl binary has no local wgpu but sovereign peer is available (Wave 120)
- **Dual-target depot proposal** — upstream impulse for `x86_64-unknown-linux-gnu` GPU builds (`infra/wateringHole/impulses/active/`) (Wave 120)
- **Wave 123 GPU pipeline validation** — full train→save→load→infer E2E validated on ironGate RTX 5070; f64 native precision confirmed (SHADER_F64, gpu.f64/df64/spirv_passthrough); coralReef shader IPC operational (shader.compile.wgsl via TCP JSON-RPC, 27ms WGSL→PTX, BLAKE3 provenance); LSTM zero-copy tests 6/6 green; dual-target depot gap reported upstream
- **Wave 123 deep debt evolution** — ecosystem namespace consolidated to single source of truth (`env_keys::DEFAULT_ECOSYSTEM_SOCKET_NAMESPACE`); 3 hardcoded `"biomeos"`/`"barraCuda"` literals evolved to constants; transport_config, neural_announce, coral_compiler/discovery all derive from shared constant; socket prefix docs clarify env var precedence
- CI: `cargo deny check`, `RUSTDOCFLAGS="-D warnings" cargo doc`, `cargo nextest` installation
- 12 new tests for `linalg.batched_tridiag_eigh` (happy paths + all error paths)
- Capability registry entry for `linalg.batched_tridiag_eigh`

### Fixed
- `needless_type_cast` clippy warning in executor_tests.rs (f64 literal suffix)
- rustdoc `private-intra-doc-links` error in `should_skip_gpu_probe` docs
- `sort_by` → `sort_by_key` in df64_rewrite tests
- `Duration::from_secs(60)` → `Duration::from_mins(1)` in test_pool

### Metrics
- **100 registered JSON-RPC methods** (98 + protocols.list)
- **4,624 tests** (708 barracuda-core + 3,916 barracuda)
- **Zero files >800L**
- **All 5 quality gates green** (fmt, clippy, doc, deny, check)

## [0.4.0] — 2026-05-12

### Added — Wave 73: Perceptron Training (Jun 3 2026)

- `SimpleMlp::from_dims(&[usize], Activation)` constructor: Xavier-uniform random
  weight initialization from layer dimensions (no pre-built weight matrices needed)
- `ml.mlp_train` now supports dimension-shorthand form: `{"layers": [36, 16], ...}`
  auto-creates network and trains from scratch; explicit-weights form preserved
- 6 new Wave 73 tests: 36→16 perceptron, 36→64→16 two-layer, batch-256 perf
  (<1s for 256 samples × 10 epochs), default activation, error paths, compat
- Wire contract matches `NEURAL_API_PERCEPTRON_DESIGN.md`:
  ```json
  {"layers": [36, 16], "inputs": [...], "targets": [...],
   "learning_rate": 0.01, "epochs": 10}
  ```
- 3 new `SimpleMlp` unit tests for `from_dims` (single/multi layer, train)

### Changed — Wave 67: Sovereign Compute FRAGO (Jun 1 2026)

- Evolved `compute.dispatch.submit` wire contract per hotSpring FRAGO:
  - Mode 1 (shader binary): when `binary_b64` present, resolves toadStool via
    Songbird `ipc.resolve` and forwards full request; falls back to tensor
    passthrough with `"routed": false` + explicit note when toadStool unavailable
  - Mode 2 (tensor): when no binary, pure tensor passthrough (unchanged)
  - Response always includes `"routed": bool` for pipeline transparency
- Added toadStool capability resolution via `DISCOVERY_SOCKET` `ipc.resolve`
- `consumed_capabilities` now advertises `"compute.dispatch.submit"` (toadStool dependency)
- 10 tests (was 9): added `submit_with_binary_and_no_toadstool_falls_back`

### Added — Wave 67: Cross-Gate Dispatch Pipeline (Jun 1 2026)

- `compute.dispatch.capabilities` IPC method: reports GPU/CPU capabilities for
  cross-gate routing (f32, f64, tensor_ops, spirv_passthrough, cpu math/stats)
- `compute.dispatch.submit` IPC method: accepts compiled shader binary (base64) +
  input data array, executes on GPU (or CPU fallback), returns `job_id`
- `compute.dispatch.result` IPC method: retrieves output data for a submitted job
- Wire-compatible with hotSpring's `cross_gate.rs` pipeline contract:
  `capability.call → dispatch.capabilities/submit/result`
- 9 new tests covering full pipeline roundtrip (capabilities → submit → result)
- Method count: 87 → 90

### Changed — Wave 67: Transport Split + Dep Bump (Jun 1 2026)

- Extracted `transport_config.rs` (113L) from `transport.rs` (805L → 707L): env resolution,
  socket paths, bind address, family ID, insecure guard — natural cohesion boundary
- Bumped `tokio` workspace dep 1.50 → 1.52 (resolved to 1.52.3)
- Re-exports maintain full backward compatibility (`ipc::transport::resolve_*` paths unchanged)
- Full audit clean: zero TODO/FIXME/HACK, zero `#[allow(`, zero production `unwrap()`

### Added — Wave 54: Graceful GPU-less Survival (May 27 2026)

- `--no-gpu-probe` CLI flag on `server` subcommand: skips wgpu adapter enumeration,
  starts immediately in cpu-shader-only mode (instant startup on GPU-less hosts)
- `BARRACUDA_NO_GPU_PROBE` env var (`1`/`true`/`yes`): same behavior via environment,
  works for both `server` and `service` modes
- 6 integration tests for env-var parsing and degraded-start behavior
- Addresses southGate ~30s startup delay and deployment stability feedback

### Added — Wave 53: Coverage Expansion (May 26 2026)

- 18 new IPC handler coverage tests (`wave53_coverage_tests.rs`):
  `stats.variance` (happy path + edge cases), `ml.esn_predict` (full E2E with
  trained ESN + state injection), `ml.mlp_train` (happy path), `stats.correlation`
  (error paths), `auth.*` dispatch integration (4 tests)
- 6 new `runtime::tokio_block_on` tests covering sync context, multi-thread runtime,
  current-thread runtime, sequential calls, and spawned tasks

### Removed — Wave 49: Ecosystem Tightening (May 25 2026)

- Fossilized `showcase/` (9 demos, 26 files) to `fossilRecord/primals/barraCuda/showcase_wave49/`
- Removed stale `target/release/barracuda` deployment patterns from 3 demo scripts
- Replaced `showcase/` with README pointer to fossil archive
- Post-primordial mandate: plasmidBin is sole binary distribution channel

### Changed — Deep Debt Remediation Sprint (May 24 2026)

- **Refactor**: `math.rs` (1046L) → `math.rs` (305L) + `stats.rs` (576L) + `signal.rs` (151L)
  - Smart domain decomposition: statistics/regression/ecology/special functions,
    signal processing, and math/activation/noise/ODE into cohesive modules
- **Refactor**: `transport.rs` trimmed from 825L → 799L (condensed verbose doc comments)
- **Hardcoding → capability-based**: BTSP provider discovery now prefers generic
  `BTSP_PROVIDER_SOCKET` and `BTSP_FAMILY_SEED` env vars over legacy `BEARDOG_*`
  names (backward compat preserved via fallback chain)
- **Dep elimination**: Removed `pollster` crate — unified all 4 sync-adapter-enumeration
  sites to existing `runtime::tokio_block_on` (works from any context: sync, tokio
  multi-thread, or current-thread)
- **Unsafe evolution**: Test env manipulation in `btsp_socket_compliance.rs` wrapped in
  safe `env_set`/`env_remove` helpers with documented SAFETY invariant (nextest isolation)

### Changed — Wave 47: Deployment Behavior Convergence (May 24 2026)

- Added `--socket` as visible alias for `--unix` CLI flag per DEPLOYMENT_BEHAVIOR_STANDARD
- Enables uniform `--socket PATH` invocation from nucleus_launcher.sh / plasmidBin

### Added — Wave 44: Outbound Neural API Startup Announce (May 23 2026)

- Outbound `primal.announce` push to biomeOS Neural API on startup
- New `ipc::neural_announce` module: socket discovery, payload build, UDS send
- 3-tier Neural API socket resolution (`$NEURAL_API_SOCKET` → XDG → `/tmp`)
- Wired into `server`, `service`, and TCP-only startup paths
- Fire-and-forget with 100ms post-bind delay (non-fatal standalone mode)
- 4 new unit tests for socket resolution and payload structure

### Changed — Wave 43: Neural API `primal.announce` Schema (May 23 2026)

- `primal.announce` upgraded to biomeOS v3.68+ Neural API schema
- Added `socket` field (UDS path for capability.call routing)
- Added `signal_tiers: ["node"]` (replaces legacy `signal_tier: "passive"`)
- Added `cost_hints: { math: 20.0, shader: 50.0, compute: 80.0 }`
- Added `latency_estimates: { math: 10, shader: 100, compute: 200 }`
- Capabilities narrowed to canonical routing domains: `["math", "shader", "compute"]`
- New `discovery_socket_path()` helper in transport module
- 2 new Neural API schema compliance tests

### Added — Sprint 73: Cross-Spring Pattern Absorption (May 20 2026)

- `stats.fit_quadratic` — quadratic model fit (normal equations) from airSpring correction pipeline
- `stats.fit_exponential` — exponential model fit (log-linearized) from airSpring correction pipeline
- `stats.fit_logarithmic` — logarithmic model fit from airSpring correction pipeline
- `stats.rarefaction_curve` — species richness rarefaction (hypergeometric) from groundSpring ecology
- `stats.gamma_fit` — Gamma distribution MLE via Thom (1958) from airSpring drought/SPI pipeline
- `stats.gamma_cdf` — Gamma CDF via regularized incomplete gamma from airSpring drought/SPI pipeline
- `signal.detect_peaks` — local maxima detection with distance/height/prominence from healthSpring ECG
- `signal.bandpass` — frequency-domain bandpass filter (FFT zeroing) from healthSpring Pan-Tompkins
- `signal.derivative` — 5-point derivative filter (Pan-Tompkins) from healthSpring ECG pipeline
- New `signal.*` IPC namespace (evolving stability tier)
- 23 new tests (regression + signal + ecology + gamma)
- 87 registered IPC methods total

### Added — Sprint 72: Universal Shader Absorption & IPC Expansion (May 20 2026)

- `stats.simpson` — Simpson diversity index D = 1 − Σ(pᵢ²) on IPC surface
- `stats.bray_curtis` — Bray-Curtis dissimilarity between abundance vectors on IPC surface
- `stats.hill` — Hill sigmoidal dose-response function on IPC surface
- 4 universal spatial compute shaders absorbed from ludoSpring:
  - `spatial/bfs_wavefront_2d.wgsl` — GPU BFS expansion for pathfinding/flood-fill
  - `spatial/dda_raycast_2d.wgsl` — batch parallel DDA raycasting
  - `spatial/fog_of_war_2d.wgsl` — progressive visibility revelation
  - `spatial/tile_lighting_2d.wgsl` — multi-source inverse-square lighting
- `SpringDomain::LUDO_SPRING` + `ShaderCategory::SpatialCompute` in provenance registry
- 13 new tests (3 methods × handler + dispatch + error, plus integration)
- 78 registered IPC methods total

### Added — Sprint 71: CG-3 Sovereign Dispatch Contract (May 19 2026)

- Documented sovereign dispatch contract in `TENSOR_WIRE_CONTRACT.md` — full field mapping between coralReef `CompileResponse` and barraCuda `ShaderDispatchInfo`, plus `compute.dispatch.submit` wire format to toadStool
- Clarified `submit_and_map` is local wgpu readback, not cross-primal sovereign contract

### Added — Sprint 70: Wave 22 Stadial Gate Compliance (May 17 2026)

- `primal.announce` — atomic self-registration for biomeOS composition (returns primal identity, methods, capabilities, signal tier, transport)
- `btsp.capabilities` — BTSP cipher suite advertisement per Dark Forest Glacial Gate Standard §5
- Method stability tier annotations for all 75 methods in `TENSOR_WIRE_CONTRACT.md`
- 4 new tests (announce handler + dispatch, btsp.capabilities handler + dispatch)

### Added — Sprint 69: `health.version` RPC (May 14 2026)

- `health.version` standalone RPC method — returns `{ primal, version, rust_version }` for trio-consistent automated version probes (plasmidBin doctor, upgrade scripts)
- 73 registered IPC methods total
- 2 new tests: direct handler + dispatch routing

### Fixed — Sprint 68: TENSOR_WIRE_CONTRACT Alignment (May 13 2026)

- `specs/TENSOR_WIRE_CONTRACT.md` batch ops table: added `sub` and `negate` (implementations shipped Sprint 66, doc lagged)
- IPC namespace table updated to reflect full 72-method coverage across all namespaces
- GEMM tensor-core routing confirmed stable (awaits coralReef HMMA codegen for execution path)

### Changed — Sprint 67: 12-Axis Deep Debt — Deprecated Ceremony Removal (May 13 2026)

- `convolve_1d_cpu` → `convolve_1d_scalar` (biosignal.rs) — removed stale `#[deprecated]` annotation
- `gradient_1d_cpu` → `gradient_1d_scalar` (gradient.rs) — removed stale `#[deprecated]` annotation
- `jackknife_leave_means_cpu` → `jackknife_leave_means_scalar` (jackknife.rs) — removed stale `#[deprecated]`+`#[expect(deprecated)]` ceremony

### Added — Sprint 66: TensorSession Lattice Ops (May 13 2026)

- `TensorSession::sub(a, b)` — elementwise subtract for leapfrog HMC integrators (GAP-HS-027)
- `TensorSession::negate(a)` — sign flip for force conventions (GAP-HS-027)
- `tensor.batch.submit` IPC: `sub` and `negate` ops wired
- 3 new session tests: sub, negate, leapfrog integration pattern

### Fixed — Sprint 65: Deep Debt Remediation (May 13 2026)

- **Named constants**: `cpu_executor` magic numbers (`4` thread fallback, `total_memory / 2`, `50 GiB/s bandwidth`) evolved to `defaults::FALLBACK_THREAD_COUNT`, `AVAILABLE_MEMORY_RATIO`, `ESTIMATED_DDR4_BANDWIDTH`.
- **Error observability**: `transport.rs` IPC write failures now logged before discarding (`tracing::debug!`). `eval_record.rs` `load_or_new` logs load failures instead of silent fallback. `creation.rs` `new_gpu`/`new_cpu` preserves inner error text in `map_err`.
- **Dead code removal**: Removed deprecated `TensorSession` type alias from `tensor_context/mod.rs` (zero remaining usages, deprecated since 0.3.12). Stale doc reference updated.

### Added — Sprint 64: hotSpring Trio Audit Evolution (May 13 2026)

- **`dispatch_path` in `precision.route`**: New response field differentiates the active dispatch tier (`"wgpu"` for local GPU, `"sovereign"` for toadStool VFIO/DRM IPC, `"unavailable"` when no compute device). Enables hotSpring and upstream primals to route workloads through the correct dispatch stack without secondary capability queries.
- **Tensor-core GEMM routing**: `kernel_router` gains `MatmulPrecision` enum (F16/BF16/TF32/F32/F64) and `KernelTarget::Sovereign` variant. `DenseMatmul` workloads with F16/BF16/TF32 precision route to `HardwareHint::TensorCore` via sovereign dispatch. F32/F64/None remains WGSL compute path. Forward-compatible stub for coralReef HMMA/WGMMA codegen.
- **Multi-GPU OOM recovery infrastructure**: `WgpuDevice` gains `oom: Arc<AtomicBool>` flag, wired in `on_uncaptured_error` for out-of-memory signals. Public API: `is_oom()`, `clear_oom()`. `BarracudaError::is_oom()` classifies OOM variants. `is_retriable()` now returns `true` for OOM (pool can migrate work to another device).

### Added — Sprint 63: Glacial Debt Niche Tasks (May 13 2026)

- **DF64 NVK E2E tests**: Two GPU-dispatched end-to-end tests for the production `compile_shader_df64` path (`test_df64_e2e_fma_gpu_dispatch`, `test_df64_e2e_kahan_summation_gpu_dispatch`). Compile DF64 kernels via the tiered sovereign pipeline, dispatch on GPU, read back f64 results, and verify against CPU reference values. Closes the gap between naga-only validation and real GPU execution.
- **LAMMPS parity benchmark** (`cargo bench --bench lammps_parity`): Lennard-Jones f64 and Yukawa f64 force kernels benchmarked at N=256/1K/4K with LAMMPS-reference timings (V100: ~2630 timesteps/s GPU, ~4000 Kokkos/CUDA). Median/P95/min reporting with pipeline warmup.
- **SciPy parity benchmark** (`cargo bench --bench scipy_parity`): `sum_f64` reduction, `variance_f64` Welford, and `cdist` Euclidean distance benchmarked at multiple sizes with NumPy/SciPy-reference timings.
- **Compilation smoke tests**: 6 new tests in `compilation.rs` covering all compilation tiers: raw WGSL, auto-downcast (f64→f32), f64 tiered sovereign, DF64 library prepend, labeled/unlabeled, f32 passthrough.

### Fixed — Sprint 62: Clippy Pedantic All-Targets Clean (May 13 2026)

- **`cargo clippy --all-targets -- -D warnings`**: now passes clean with zero warnings. Fixed 9 test-code lints: `suboptimal_flops` (mul_add evolution in PBC minimum image + linear target + nautilus observe), `assert_eq!(bool, true)` → `assert!(bool)`, `cast_lossless` (i32 → f64::from), `single_char_pattern` (contains("n") → contains('n')).
- **Fresh 12-axis audit**: all axes confirmed clean. 1,160 `.rs` files, zero actionable findings. Max file: 793L (transport.rs). All external deps pure Rust.

### Changed — Sprint 61: Diesel Engine Migration Prep (May 13 2026)

- **Doc comment evolution**: `backend.rs`, `compilation.rs`, `workarounds.rs` — updated all `coral-driver` hardware runtime references to toadStool. Compiler-domain references (coralReef) remain correct per permanent allocation.
- **hotSpring forward-compat**: `fleet_client.rs` now discovers toadStool sockets first (`$TOADSTOOL_RUN_DIR`, `/run/toadstool`) before falling back to legacy coralReef paths. `primal_bridge.rs` gains `toadstool → toadstool-glowplug` alias. Fleet file tries `toadstool-ember-fleet.json` before `coral-ember-fleet.json`.

### Fixed — Sprint 60: Registry Drift + Clean Audit (May 13 2026)

- **`registry_tests.rs`**: evolved hardcoded `== 71` assertion to sanity floor (`>= 70`) + uniqueness check. Prevents future drift when methods are added. Flagged by ProjectNUCLEUS deep debt audit.
- **Fresh 12-axis audit**: zero actionable findings across all 1,160 `.rs` files. `cc` transitive dep confirmed phantom (blake3 `pure` skips C compilation).

### Changed — Sprint 59: 12-Axis Deep Debt Audit + Docs Hygiene (May 12 2026)

- **`method_gate.rs`**: replaced hardcoded `"barraCuda"` string literal with `crate::PRIMAL_NAME` constant — eliminates the last hardcoded primal identity string in production code.
- **`precision_brain_tests.rs` split**: extracted 3 trio contract E2E tests (403L) into `precision_brain_trio_e2e_tests.rs` — the only file exceeding 800L (862L, test-only) is now split to 461L + 407L. Zero files >800L in the entire workspace.
- **Root docs refreshed**: `SOVEREIGN_PIPELINE_TRACKER.md`, `SPRING_ABSORPTION.md`, `PURE_RUST_EVOLUTION.md` updated from 0.3.12/May 7 to 0.4.0/May 12. `BREAKING_CHANGES.md` reconciled with 0.4.0 entry.
- **12-axis audit clean bill**: zero unsafe (except spirv passthrough), zero unwrap/expect (except 2 documented in runtime.rs), zero TODO/FIXME/HACK, zero production mocks, zero println in library, zero Result\<T,String\>/Box\<dyn Error\>, zero async-trait/lazy_static/once_cell, all #[expect] with reasons, all IPs named constants with env overrides.

### Added — Sprint 58: Precision Route Advisory Method (May 12 2026)

- **`precision.route` IPC method** (Pass 14 convergence): Exposes `PrecisionBrain`'s domain→tier routing over JSON-RPC. Upstream primals (hotSpring, springs) can query the recommended precision tier, hardware hint, FMA safety, and compiler requirements for any of the 15 physics domains.
  - Wire contract: `{ "domain": "lattice_qcd" }` → `{ "recommended_tier": "DF64", "fma_safe": true, "requires_compiler": true, "hardware_hint": "compute", "rationale": "...", "needs_sovereign_compile": bool, "adapter": "..." }`.
  - No-GPU fallback: returns domain minimum tier requirements as advisory when no GPU is initialized.
  - Runtime coral detection via `is_coral_available()` — routes through `PrecisionBrain::from_device_with_coral` when coralReef is discoverable.
  - 22 new tests: 4 param validation error paths, 15 domain-specific no-GPU routing assertions, 1 response structure completeness check, 2 dispatch integration tests (bare + namespace-prefixed).
  - 72 registered methods (was 71).

### Added — Sprint 57: Trio Contract E2E Validation (May 12 2026)

- **3 trio contract E2E integration tests** (feature-gated `sovereign-dispatch`): Validate the complete data-flow contract between barraCuda (WHAT), coralReef (HOW), and toadStool (WHERE).
  - `trio_contract_e2e_lattice_qcd_f64_dispatch`: PrecisionBrain routes `LatticeQcd` → F64 tier → `build_precision_advice` → `PrecisionAdvice` wire format verified → mock toadStool receives `hardware_hint:"compute"`, `gpr_count:48`, `shared_mem_bytes:2048`, `barrier_count:1`.
  - `trio_contract_e2e_gradient_flow_df64_dispatch`: PrecisionBrain routes `GradientFlow` → DF64 tier → `df64_naga_poisoned:true` in advice → mock toadStool receives `hardware_hint:"compute"`.
  - `trio_contract_e2e_tensor_core_f16_dispatch`: F16 precision → `HardwareHint::TensorCore` → mock toadStool receives `hardware_hint:"tensor_core"`. Validates MMA GEMM routing for mixed-precision iterative refinement.
- Each test chains the full pipeline: PrecisionBrain domain routing → PrecisionAdvice construction → coralReef wire format verification → ShaderDispatchInfo from compile metadata → mock TCP toadStool server assertion on received JSON-RPC.

### Release — Stadial Gate (Springs Convergence)

barraCuda 0.4.0 is the stadial gate release where the Compute Trio springs converge.
This version marks architectural completion of the sovereign compute pipeline.

**Highlights:**
- **15-tier precision ladder** (Binary→DF128): full `PrecisionTier::recommended_hardware_hint()` mapping to toadStool hardware units. TensorCore routing for F16/BF16/TF32/FP8. Compute routing for F32/F64/DF64/QF128/DF128/quantized. Contract documented for toadStool dispatch.
- **Dispatch wire extraction**: `sovereign_dispatch_wire.rs` encapsulates all JSON-RPC wire protocol for `compute.dispatch.submit`. Error-path hardened (5 integration tests with mock TCP servers). `HardwareHint` serialization verified for all 6 variants.
- **IPC coverage sweep**: 72 registered methods (71 at Sprint 56d + `precision.route` Sprint 58), all exercised. 54+ new CPU-testable handler tests across Sprint 56b-d. Zero registered-but-untested handlers.
- **BTSP hardening**: Phase 1-2 delegated to bearDog via IPC. Phase 3 local crypto retained for per-frame AEAD performance (documented rationale). Crypto delegation architecture documented in `btsp_frame.rs`/`btsp.rs`.
- **bearDog crypto audit complete**: All local `chacha20poly1305`/`hkdf`/`hmac`/`sha2` usage serves the per-frame hot path and is NOT redundant with bearDog session establishment. Cannot be removed or gated behind `#[cfg(test)]`.
- **12-axis deep debt**: clean bill of health. All files <800L. Zero unsafe. Zero unwrap. Zero hardcoding. Zero production mocks. Clippy all+pedantic+nursery clean. Cargo doc zero warnings.

### Changed

- Workspace version bumped from 0.3.13 → 0.4.0 (stadial gate)
- `PrecisionTier::recommended_hardware_hint()` doc now explicitly states the toadStool dispatch contract
- `sovereign_device.rs` wire serialization fully delegated to `sovereign_dispatch_wire.rs`

---

## [0.3.13] — 2026-05-12

### Added — Sprint 56d: Precision Ladder + Dispatch Wire Hardening (May 12 2026)

- **`PrecisionTier::recommended_hardware_hint()`**: Maps all 15 precision tiers to their natural hardware unit. TensorCore for F16/BF16/TF32/FP8-E4M3/FP8-E5M2 (MMA-accelerated). Compute for F32/F64/F64Precise/DF64/QF128/DF128/Binary/Int2/Q4/Q8 (ALU path).
- **`PrecisionTier::requires_compiler_support()`**: Documents which tiers require coralReef compiler involvement (MMA emission, f32-pair rewrite, FMA suppression, multi-word expansion) vs pure barraCuda dispatch.
- **`.hardware_hint()` builder method on `ComputeDispatch`**: Allows explicit hardware routing override (e.g., TensorCore for F16 MMA workloads). Default remains Compute when not specified.
- **Precision ladder integration test**: Walks F32→DF64→F64 tiers through the full `PrecisionBrain → build_precision_advice → HardwareHint` chain, verifying correct hardware unit emitted at each level. Tensor core tier test validates MMA routing.
- **5 dispatch wire error-path tests** (`sovereign_dispatch_wire::tests`): Connection refused, malformed HTTP response, JSON-RPC error propagation (GPU memory exhausted), successful output buffer readback with data verification, hardware hint serialization for all 6 variants via mock TCP servers.
- **9 IPC coverage gap tests**: `tensor.matmul_inline` (5 tests: missing params, empty lhs, shape mismatch, 2×2 happy path, non-square multiply) and `linalg.graph_laplacian` (4 tests: missing adjacency, missing n, size mismatch, triangle graph happy path). Zero registered-but-never-exercised handlers remain.
- **bearDog crypto delegation documentation**: Architectural boundary documented in `btsp_frame.rs` and `btsp.rs`. Phase 1-2 delegated to bearDog (`btsp.session.create`/`btsp.session.verify`). Local crypto retained for Phase 3 HKDF key derivation + per-frame ChaCha20-Poly1305/HMAC-SHA256 (performance rationale: per-frame IPC delegation prohibitive).

### Added — Sprint 56c: Independent Evolution Execution (May 12 2026)

- **45 new CPU coverage tests** (barracuda-core: 447→492 tests): Complete handler-level coverage for `ode.step` (8 tests), `stats.covariance`/`stats.spearman`/`stats.fit_linear`/`stats.empirical_spectral_density` (9 tests), `spectral.fft`/`spectral.power_spectrum` (6 tests), `linalg.solve` (5 tests), `nautilus.*` full lifecycle (9 tests), `ml.mlp_train` (5 tests), `ml.esn_predict` (3 tests). All exercise validation and happy paths on CPU without GPU hardware.
- **`SovereignDevice` precision advice wiring**: `live_compile()` now accepts optional `PrecisionAdvice` from dispatch descriptor `f64_shader`/`df64_shader` flags. Routes to `compile_wgsl_with_advice()` when advice is present, giving coralReef full precision context for informed f64 transcendental lowering decisions.
- **4 sovereign integration tests** (feature-gated `sovereign-dispatch`): Validate `PrecisionBrain → build_precision_advice → PrecisionAdvice → coral wire format` chain. Covers F64 domain routing, DF64 domain routing, F32 (no-advice) path, and serialization round-trip.
- **DF64 NVK Yukawa verification prep**: Production `yukawa_df64.wgsl` naga validation test (combined with DF64 preamble). CPU reference Yukawa implementation with analytical verification (two-particle: Newton's 3rd law, exp(-κr)(1+κr)/r² force magnitude, symmetric PE). Ready for hardware dispatch when NVK access available.

### Confirmed — Sprint 56b: Compute Trio Wave 8 Triage (May 11 2026)

- **Compute Trio Ready**: primalSpring audit confirms barraCuda is compute trio ready with zero code changes required. SovereignDevice dispatch E2E path has been live since Sprint 48 — calls `shader.compile.wgsl` on coralReef and `compute.dispatch.submit` on toadStool via capability-based IPC discovery. Sovereign dispatch activates automatically when trio peers are discoverable in composition.
- **4-tier fallback confirmed**: wgpu GPU → wgpu CPU → Sovereign IPC → scalar degradation. Order is wgpu-first intentionally (local GPU latency < IPC roundtrip).
- **Gate 3 passing**: `stats.mean([2, 4, 6, 8]) = 5.0` round-trip validated with 3 coverage tests.
- **Crypto IPC delegation deferred**: bearDog Wave 101 ships `crypto.hkdf_sha256` + `crypto.hmac_verify`, but per-frame ChaCha20-Poly1305 AEAD has no bearDog surface and cannot be delegated without prohibitive latency. Correct long-term path: shared `btsp-crypto` crate.
- **12-axis deep debt audit clean**: All files under 800L (max 793), zero unsafe (1 wgpu tracked), zero non-Rust deps, zero hardcoding, zero production mocks/stubs, clippy all+pedantic+nursery passes clean.

### Changed — Sprint 56: 12-Axis Deep Debt — Linalg Module Extraction (May 8 2026)

- **`math.rs` smart refactored (892→674L)**: 4 linear algebra handlers (`linalg_solve`, `linalg_eigenvalues`, `linalg_svd`, `linalg_qr`) extracted to dedicated `linalg.rs` module (225L). Domain-aligned split — linalg is a distinct mathematical subdomain. Dispatch updated (`linalg::*` instead of `math::*`). Test imports updated. Zero files >800L across entire codebase. 12-axis deep debt audit: clean bill on all axes.

### Added — Sprint 55: GAP-11 Complete — MLP Training + Nautilus Sessions (May 8 2026)

- **`SimpleMlp::train()`**: Full backpropagation training via mini-batch SGD. Supports all 5 activation functions (ReLU, Tanh, Sigmoid, GELU, Identity) with analytical derivatives. `TrainConfig` for learning rate and epochs. `TrainError` typed error enum.
- **`ml.mlp_train`** JSON-RPC method: inline-data MLP training. Accepts architecture, training data, hyperparameters; returns trained weights and final MSE. Closes GAP-11 SimpleMlp training gap.
- **Nautilus server sessions (Path B)**: In-process session store (`LazyLock<RwLock<HashMap<SessionId, NautilusBrain>>>`). Follows the toadStool `job_id` pattern from the Stateful API Architecture Advisory.
- **`nautilus.create`**: create a new brain session (returns `session_id`)
- **`nautilus.observe`**: record HMC observations into a session
- **`nautilus.train`**: evolve the shell and train on accumulated observations
- **`nautilus.predict`**: predict observables for a given β
- **`nautilus.export`**: export full brain state as JSON for persistence
- **`nautilus.import`**: restore a brain from previously exported JSON
- GAP-11 fully closed: 18/18. All 4 deferred methods now have complete IPC surfaces.

### Added — Sprint 54: Stateful IPC Surface (Path A) + Method Gate (JH-0) (May 7 2026)

- **`ode.step`** JSON-RPC method: stateless RK4 integration of linear ODE systems (dy/dt = A*y + b). Client sends current state, A matrix, forcing vector, dt, n_steps; receives final state and t_final. Path A (client-managed snapshots) per Stateful API Architecture Advisory.
- **`ml.esn_predict`** JSON-RPC method: stateless ESN prediction. Client sends serialized weights JSON, optional reservoir state snapshot, and input vector; receives prediction and new reservoir state for subsequent calls. Path A (client-managed state) per Advisory.
- **`EsnClassifier::get_state`/`set_state`**: public accessors for reservoir state vector, enabling IPC round-tripping without internal mutation.
- **Method Gate (JH-0)**: Pre-dispatch capability authorization per `METHOD_GATE_STANDARD.md` v1.0. Classifies all methods into Public (health, identity, capabilities, auth introspection) and Protected (everything else). Default: permissive mode (log-only). Enforced mode via `BARRACUDA_AUTH_MODE=enforced`. Bearer token extraction from `params._auth.bearer`. Error codes: `-32001 PERMISSION_DENIED`, `-32000 UNAUTHORIZED`.
- **`auth.check`**, **`auth.mode`**, **`auth.peer_info`** JSON-RPC methods: gate introspection endpoints per JH-0 standard.
- Total registered methods: 71 (was 59). All quality gates green: fmt, clippy -D warnings, doc -D warnings, deny, 280+ tests pass.

## [0.3.12] — 2026-05-05

### Changed — Sprint 53: Phase 58b GPU API Drift Documentation (May 5 2026)

- **`submit_and_poll` deprecation notice**: Documented the `WgpuDevice::submit_and_poll` → `submit_and_map<T>` breaking change in `BREAKING_CHANGES.md` with full migration guide. Resolves primalSpring Phase 58b "GPU API drift" audit item. The old double-poll pattern was replaced by single-poll `submit_and_map` in 0.3.5 (Mar 15) and the dead method removed in Sprint 42 (Apr 13). wetSpring's `bio/pairwise_l2_gpu.rs` one-line migration: replace `submit_and_poll` + `map_staging_buffer` with `submit_and_map`.
- **Discovery escalation hierarchy**: Documented barraCuda's participation across all relevant tiers in `BREAKING_CHANGES.md`. Tier 1 (Songbird `ipc.resolve`) supported since Sprint 47. Tier 3 (UDS `math.sock`), Tier 4 (discovery file manifest), Tier 5 (TCP 9740) supported since inception.
- All quality gates green: fmt, clippy -D warnings

### Fixed — Sprint 52: Phase 58 Audit Response (May 4 2026)

- **Response format standardization**: Added `result` key to 5 methods that returned domain-specific keys only (`stats.chi_squared`, `stats.anova_oneway`, `linalg.svd`, `linalg.qr`, `stats.empirical_spectral_density`, `graph.belief_propagation`). Backward-compatible — existing domain keys preserved alongside new `result` key. Resolves primalSpring Phase 58 "flex key" gap for all consumers.
- **Phase 58 audit triage**: HIGH priority (Phase 3 transport encryption) confirmed resolved in Sprint 51b. MEDIUM priority (12 JSON-RPC surface gaps) — all 4 priority methods (`linalg.eigh`, `stats.pearson`, `stats.chi_squared`, `stats.shannon`) confirmed wired since Sprint 49/50. Remaining methods (ESN v2, nautilus) are stateful and require session APIs.
- All quality gates green: fmt, clippy -D warnings, 292 barracuda-core tests pass

### Fixed — Sprint 51b: Phase 3 Transport Switch Verification (May 3 2026)

- **BufReader data loss on negotiate transition** (interop gap): `handle_connection` previously called `buf_reader.into_inner()` when switching to encrypted framing after `btsp.negotiate` — discarding any bytes already buffered by the 8KB read-ahead. Under pipelining or fast loopback, the first encrypted frame could be silently dropped. Fixed by passing `buf_reader` directly (preserves buffered data; `BufReader<R>` satisfies `AsyncRead`)
- **`client_nonce` incorporated in HKDF derivation**: Per BTSP spec, HKDF salt is now `client_nonce || server_nonce` (was server_nonce only). Client sends `client_nonce` hex in params; server concatenates both nonces as HKDF salt. Backward-compatible: empty client_nonce degrades to server_nonce-only salt
- **Discovery extraction**: security-provider discovery functions (113 lines) extracted from `btsp.rs` to `btsp_discovery.rs` — btsp.rs 831→721 lines
- **4 new live-validation tests**: `negotiate_then_encrypted_frame_loop` (full end-to-end: negotiate → derive key → send encrypted frame → receive encrypted response), `negotiate_pipelined_frame_not_lost` (BufReader buffering preservation), `negotiate_phase3_client_nonce_affects_derived_key`, `negotiate_phase3_same_client_nonce_same_server_nonce_yields_same_key`
- All quality gates green: fmt, clippy -D warnings, doc -D warnings, deny, 292 barracuda-core tests pass

### Added — Sprint 51: BTSP Phase 3 `btsp.negotiate` (May 2 2026)

- **`btsp.negotiate` server handler**: Phase 3 cipher upgrade — validates session_id, generates 12-byte random server nonce, derives session keys via HKDF-SHA256 (handshake_key + server_nonce), returns `{"cipher":"chacha20-poly1305","server_nonce":"<hex>"}`. Graceful NULL cipher fallback when key material unavailable or unsupported cipher requested
- **Transport-layer integration**: `handle_connection` now threads `BtspSession` through from handshake. On successful negotiate with keyed cipher, seamlessly switches from plaintext NDJSON to encrypted `BtspFrameReader`/`BtspFrameWriter` framing — zero application-layer disruption
- **IPC method count**: 58 → **59** registered methods (btsp.negotiate)
- **`register_with_discovery` extracted**: moved from `transport.rs` to `discovery.rs` (transport.rs 799→787 lines) — discovery logic belongs with discovery module
- **`BtspCipher` enhanced**: `from_wire` now accepts `chacha20-poly1305` (hyphenated wire name from primalSpring spec); new `wire_name()` method for canonical wire serialization
- **Session key always captured**: Phase 1 handshake now stores session_key from verify response even when cipher is NULL — key material available for Phase 3 negotiate
- **`hkdf` dependency**: added `hkdf 0.12` to workspace (pure Rust, RustCrypto)
- **10 new tests**: negotiate happy path (ChaCha20-Poly1305 key derivation, 12-byte nonce, 32-byte derived key), NULL fallback (no key material), NULL fallback (unsupported cipher), invalid session_id, missing session_id, nonce randomness (two invocations produce different nonces), wire_name roundtrip, hyphenated cipher from_wire, dispatch fallback (no session returns -32600)
- All quality gates green: fmt, clippy -D warnings, doc -D warnings, deny licenses+bans, 288 barracuda-core tests + 2,107 barracuda tests + 16 naga-exec tests

### Added — Sprint 50: Phase 56 PG-47 + Graph PGM (May 1 2026)

- **PG-47 resolved**: `stats.entropy` alias wired → dispatches to `stats.shannon` (Shannon entropy). primalSpring callers using `stats.entropy` no longer get method-not-found
- **`graph.belief_propagation`**: chain PGM forward pass (HMM-like) via `barracuda::linalg::belief_propagation_chain`. Accepts `input` dist, `transitions` (array of flat row-major matrices), `layer_dims`
- **IPC method count**: 56 → **58** registered methods
- **graph.rs module**: extracted `linalg.graph_laplacian` + `graph.belief_propagation` from `math.rs` into dedicated `methods/graph.rs` (math.rs 837→760 lines)
- **Sprint 50 coverage tests**: 7 tests covering stats.entropy alias, Shannon frequencies path, Shannon missing params, belief propagation identity/two-layer/missing-input/mismatched-lengths
- **BTSP Phase 3 assessment**: server-side relay + ChaCha20-Poly1305 framing already wired; client-side BTSP deferred to sourDough scaffold; X25519 ECDH by-design BearDog-side

### Added — Sprint 49: IPC Surface Expansion Phase 2 (Apr 30 2026)

- **6 new JSON-RPC methods** (50 → 56): `stats.shannon` (Shannon entropy from counts/frequencies), `stats.covariance` (sample covariance), `stats.spearman` (Spearman rank correlation), `stats.fit_linear` (simple linear regression with R²/RMSE), `stats.empirical_spectral_density` (eigenvalue histogram), `linalg.graph_laplacian` (L = D − A)
- **`linalg.eigenvalues` / `stats.eigh` enhanced**: now returns both eigenvalues AND eigenvectors (column-major V matrix); backwards-compatible (`result` field still contains eigenvalues)
- Closes 6 of the 18 IPC surface gaps from primalSpring `PRIMAL_GAPS.md` GAP-11 (`stats.pearson`, `stats.chi_squared`, `linalg.solve`, `ml.mlp_forward` already resolved in Sprint 45)
- Phase 56c audit items reconciled: BufReader edge-case (resolved Sprint 43), 29 shader absorption (resolved Sprint 43), batched OdeRK45F64 (low priority, deferred)

### Changed — Sprint 48b: 12-Axis Deep Debt Audit + Remediation (Apr 29 2026)

- **cpu_executor correctness**: `execute_binary_cpu` and `execute_reduce_cpu` silent `_ => 0.0` fallbacks evolved to typed `BarracudaError::InvalidOperation` errors — was producing all-zero tensors for unhandled `MathOp` variants
- **autotune named constants**: bare `256` default → `WORKGROUP_SIZE_1D`; sweep `[32, 64, 128, 256]` → `CALIBRATION_WG_SIZES`; test size → `CALIBRATION_TEST_SIZE`; non-serde `let _ = read_to_string` → `tracing::debug`
- **BatchGuard Drop observability**: `let _ = self.ctx.end_batch()` → `tracing::debug` on failure
- **npu_executor named constant**: `_ => 0.5` default score → `NPU_SCORE_DEFAULT`
- 12-axis audit confirmed clean across all axes

### Changed — Sprint 48: BTSP-BARRACUDA-WIRE Closure + tarpc Cipher Enforcement (Apr 29 2026)

- **BTSP-BARRACUDA-WIRE gap closed**: `PRIMAL_GAPS.md` entry confirmed stale — full 7-step relay (`ClientHello` → `session.create` → `ServerHello` → `ChallengeResponse` → `session.verify` → `HandshakeComplete` → `BtspSession`) has been implemented since Sprint 44h-44i
- **tarpc keyed-cipher enforcement**: `serve_tarpc_unix` now rejects connections that negotiated a keyed cipher (ChaCha20-Poly1305 or HMAC-SHA256) with a diagnostic log — tarpc's binary `LengthDelimitedCodec` framing is incompatible with BTSP frame encryption; JSON-RPC is the correct transport for encrypted connections
- **2 new full-relay integration tests**: `btsp_full_relay_authenticated_null_cipher` (mock security provider, 7-step happy path, asserts `BtspOutcome::Authenticated(Null)`) and `btsp_full_relay_rejected_by_provider` (session.verify rejection, asserts `BtspOutcome::Rejected`). 26 BTSP compliance tests total (was 22)
- `tempfile` added as dev-dependency for integration test temp sockets

### Changed — Sprint 47b: Deep Debt — Role-Based Naming + naga-exec Correctness (Apr 28 2026)

- **Role-based naming**: `register_with_songbird()`→`register_with_discovery()`, `songbird_capability_domains()`→`discovery_capability_domains()`, `SONGBIRD_EXCLUDED_DOMAINS`→`DISCOVERY_EXCLUDED_DOMAINS` — zero primal-specific names in registration path
- **naga-exec correctness**: `binary_*_arr` silent `_ => 0.0` fallbacks → typed `NagaExecError::TypeMismatch` errors
- **Observability**: `autotune.rs` silent `let _ = fs::write` → `tracing::debug` on failure

### Added — Sprint 47: Discovery Self-Registration (Apr 28 2026)

- **`register_with_discovery()`** in `transport.rs` — `ipc.register` RPC to the discovery service via `DISCOVERY_SOCKET` UDS at startup, fire-and-forget
- **`discovery_capability_domains()`** in `discovery.rs` — derives 11 semantic capability tags from `REGISTERED_METHODS` (tensor, math, stats, linalg, ml, spectral, activation, noise, rng, fhe, device), excluding meta domains
- Wired into all startup paths (UDS server, TCP-only, service mode)
- Per primalSpring Phase 55b upstream guidance

### Changed — Sprint 46: NUCLEUS Env Var Wiring (Apr 28 2026)

- **`BEARDOG_SOCKET` / `BTSP_PROVIDER_SOCKET`** env vars wired as preferred discovery path in `discover_security_provider()` — composition-injected socket path checked before filesystem scan fallback
- **`DISCOVERY_SOCKET`** (discovery service) wired as async fallback via `ipc.resolve` RPC when local discovery and env var resolution both fail
- **`FAMILY_SEED` error message** corrected to list all 3 fallback env var names (was missing `BIOMEOS_FAMILY_SEED`)
- Per `NUCLEUS_TWO_TIER_CRYPTO_MODEL.md` (primalSpring Phase 55)

### Changed — Sprint 46b: Role-Based Naming + 12-Axis Audit (Apr 28 2026)

- **Role-based naming** in `btsp.rs`: `beardog_stream`→`provider_stream`, `beardog`→`provider`, `beardog_rpc`→`security_provider_rpc` — zero hardcoded sibling primal names in runtime code
- **12-axis deep debt audit** clean bill: zero TODO/FIXME, zero `unwrap()`/`expect()` regressions, zero mocks in production, all production `.rs` under 800L

### Added — Sprint 45: JSON-RPC Surface Expansion (Apr 26 2026)

- **11 new method registrations (39→50)** for neuralSpring parity:
  - `stats.eigh` — alias for `linalg.eigenvalues`
  - `stats.pearson` — alias for `stats.correlation`
  - `linalg.svd` — singular value decomposition (CPU inline-data)
  - `linalg.qr` — QR decomposition via Householder reflections (CPU inline-data)
  - `stats.chi_squared` — Pearson's chi-squared goodness-of-fit test with p-value
  - `stats.anova_oneway` — one-way ANOVA F-test with F-distribution p-value
  - `activation.softmax` — exp-normalize softmax (CPU inline-data)
  - `activation.gelu` — GELU activation via `barracuda::activations::gelu_batch`
  - `spectral.stft` — short-time Fourier transform with Hann window (CPU inline-data)
  - `ml.mlp_forward` — MLP forward pass via `SimpleMlp` (CPU inline-data)
  - `ml.attention` — scaled dot-product attention (CPU inline-data)
- New `methods/ml.rs` module for the `ml.*` IPC namespace
- F-distribution survival function via regularized incomplete beta (continued fraction)
- 36 new coverage tests across `sprint45_tests.rs` and `ml_tests.rs`

### Changed — Sprint 44g: BTSP Wire Fix — writer.shutdown() → flush() (Apr 24 2026)

- **`security_provider_rpc()` in `btsp.rs`**: replaced `writer.shutdown().await` with `writer.flush().await`. Shutdown sent TCP FIN to BearDog, causing it to close the connection before responding — `btsp.session.create` could succeed (race condition) but `btsp.session.verify` response was always lost, stalling handshakes after ChallengeResponse. Per `BTSP_WIRE_CONVERGENCE_APR24_2026.md` handoff from primalSpring Phase 45c.
- All 28 btsp unit + 5 integration tests pass.

### Changed — Sprint 44f: Deep Debt — Smart Refactoring + 12-Axis Clean (Apr 20 2026)

- **`sovereign_device.rs` smart refactoring** (924→773L): Extracted `query_dispatch_arch`
  to `sovereign_discovery.rs` (natural domain boundary — discovery logic in discovery module).
  Extracted test module to `sovereign_device_tests.rs`.
- **`btsp.rs` smart refactoring** (815→678L): Extracted test module to `btsp_tests.rs`.
- **Zero production `.rs` files over 800 lines** across entire codebase.
- **12-axis deep debt audit clean**: Zero TODO/FIXME, zero production unwrap, zero
  async-trait/Box\<dyn Error\>/Result\<T,String\> in production, zero println in lib,
  zero mocks in production, zero hardcoded primal names in runtime, all deps pure Rust,
  zero bare `#[allow(` — all `#[expect(reason)]`, single documented `unsafe` (wgpu spirv
  passthrough in barracuda-spirv, pending upstream).

### Fixed — Sprint 44e: Phase 45c BTSP Relay Alignment (Apr 20 2026)

- **BTSP ClientHello detection**: `is_btsp_client_hello()` now accepts both
  `{"type":"ClientHello"}` (legacy) and `{"protocol":"btsp"}` (primalSpring
  JSON-line format). Fixes handshake failures when primalSpring connects.
- **`session_create_rpc` sends `family_seed`**: BearDog requires the literal
  base64-encoded family seed, not just a family ID reference. New
  `resolve_family_seed_b64()` reads `BEARDOG_FAMILY_SEED`/`FAMILY_SEED` env,
  hex-decodes, and re-encodes as base64.
- **`session_verify_rpc` field alignment**: Now sends `session_token` (not
  `session_id`), `response` (not `hmac`), plus `client_ephemeral_pub` and
  `preferred_cipher` — all required by BearDog.
- **Field name fallbacks**: `session.create` response reads `session_token`
  with `session_id` fallback. `ChallengeResponse` reads `response` with
  `hmac` fallback. Ensures compatibility across BearDog versions.
- **Upstream clippy fix**: `sovereign_device.rs` redundant closure evolved
  to method reference (`serde_json::Value::as_u64`/`as_array`).
- 7 new tests for BTSP detection, hex codec, and seed resolution.

### Changed — Sprint 44d: Deep Debt — Magic Number Evolution (Apr 20 2026)

- **Workgroup size constants**: `WORKGROUP_SIZE_MEDIUM = 128` added to capability
  constants module. 12 production files evolved from bare `256u32`/`128u32`/`64u32`
  to `WORKGROUP_SIZE_1D`/`WORKGROUP_SIZE_MEDIUM`/`WORKGROUP_SIZE_COMPACT` (`add.rs`,
  `mul.rs`, `fma.rs`, `sparse_matmul_quantized.rs`, `fhe_ntt/compute.rs`,
  `fhe_intt/compute.rs`, `fused_kl_divergence_f64.rs`, `fused_chi_squared_f64.rs`,
  `cumprod_f64.rs`).
- **chi_squared.rs**: bisection lower bracket `0.001` evolved to `BISECTION_LOWER_BRACKET`
  named constant.

### Added — Sprint 44c: Phase 45 Audit — CPU Tensor Fallback (Apr 20 2026)

- **CPU fallback for handle-based tensor ops**: `tensor.create`, `tensor.matmul`,
  `tensor.add`, `tensor.scale`, `tensor.clamp`, `tensor.reduce`, `tensor.sigmoid`
  now work on headless hosts without GPU via `CpuTensor` store. GPU path preferred
  when available; transparent to callers. Response includes `"backend": "cpu"` when
  CPU path is used. Resolves primalSpring Phase 45 gap #6.
- **IPC namespace guide**: Tensor Wire Contract updated with 9-namespace reference
  table documenting which namespace to use for what (`tensor.*`, `stats.*`,
  `activation.*`, `linalg.*`, `spectral.*`, `noise.*`, `fhe.*`, `math.*`, `compute.*`).
- **Socket naming documentation**: Authoritative socket (`math.sock` / `math-{fid}.sock`)
  vs legacy symlink (`barracuda.sock`) clarified in wire contract.
- 2 new CPU tensor roundtrip tests (create→matmul→reduce, add/scale/clamp/sigmoid).

### Added — Sprint 44: primalSpring Composition Audit (Apr 20 2026)

- **6 new JSON-RPC methods** (32→39 registered): `stats.variance`, `stats.correlation`,
  `linalg.solve`, `linalg.eigenvalues`, `spectral.fft`, `spectral.power_spectrum`.
  Unblocks Level 5 NUCLEUS certification for wetSpring, healthSpring, neuralSpring.
- **`tensor.matmul_inline`**: inline-data matrix multiply (no handle round-trip).
  Springs send `lhs`/`rhs` as nested arrays, receive product matrix directly.
- **2 new IPC domains**: `linalg` (CPU inline-data linear algebra), `spectral`
  (CPU inline-data spectral analysis). Discovery `domain_description` updated.
- **`stats.std_dev`/`stats.variance` convention metadata**: response includes
  `"convention": "sample", "denominator": "N-1"` so springs know which to expect.

### Fixed — Sprint 44: Science Correctness & Schema (Apr 20 2026)

- **Fitts' law Shannon formula**: corrected from `log₂(2D/W + 1)` to `log₂(D/W + 1)`
  per MacKenzie 1992 / ISO 9241-411. The `2*` factor was incorrect for Shannon.
- **Response schema standardized**: all scalar-returning methods now include a
  `"result"` key (`activation.fitts`, `activation.hick`, `tensor.reduce`).
  Springs can uniformly extract `response["result"]` for any method.

### Changed — Sprint 43b: Deep Debt Evolution (Apr 15 2026)

- **Smart WGSL refactoring**: `math_f64.wgsl` 840→725 lines. 10 fossil functions
  + Newton-Raphson `sqrt_f64` extracted to `math_f64_fossils.wgsl` (134L). `asin_f64`
  evolved from fossil `sqrt_f64` to native `sqrt()` (probe-confirmed on all SHADER_F64
  hardware). Fossil→active dependency edge eliminated. `math_f64_preamble()` updated
  for 3-file inclusion (fossils + core + special).
- **biomeos namespace hardcoding evolved**: `ECOSYSTEM_SOCKET_NAMESPACE` (discovery.rs)
  and `ECOSYSTEM_SOCKET_DIR` (transport.rs) evolved from public constants to private
  defaults with `BIOMEOS_SOCKET_DIR` env var override. Consistent env-driven namespace
  resolution across both crates. All 4 discovery function call sites updated.
- **HMAC expect elimination**: 2 `expect("HMAC accepts any key size")` in `btsp_frame.rs`
  evolved to `map_err` with typed `BtspFrameError::AuthFailed`. `compute_hmac` return type
  evolved from `Vec<u8>` to `Result<Vec<u8>, BtspFrameError>`. Zero `expect()` in crypto paths.
- **12-axis deep debt audit**: all `.rs` files under 800L; zero TODO/FIXME/HACK; zero
  `Result<T, String>` in production; zero `println!` in library code; zero mocks in
  production; all deps pure Rust; single `unsafe` (barracuda-spirv wgpu passthrough).
- **Benchmark assessment**: Kokkos parity bench operational, in-crate benchmark framework
  with matmul/activations/reductions/convolutions. No Python CPU baselines in-tree
  (scipy/numpy referenced in docs only). No Criterion (custom harness throughout).

### Changed — Sprint 43: BTSP Phase 3, BufReader Fix & Gap Resolution (Apr 15 2026)

- **BTSP Phase 3 post-handshake stream encryption**: `BtspCipher` enum
  (Null/HmacPlain/ChaCha20Poly1305), `BtspSession` struct with session_key + cipher,
  `BtspFrameReader<R>`/`BtspFrameWriter<W>` length-prefixed frame I/O per
  `BTSP_PROTOCOL_STANDARD.md` §Wire Framing (4-byte BE, 16 MiB max). Pure Rust crypto
  via `chacha20poly1305` + `hmac` + `sha2` (RustCrypto). Counter-based nonce generation.
  Tamper detection for all cipher suites. 14 new frame tests.
- **Transport integration**: `handle_btsp_connection` for encrypted framing on TCP and
  UDS accept loops. Automatic cipher routing (non-null → framed, null/dev/degraded → NDJSON).
- **BufReader lifetime fix**: Single `BufReader` across entire handshake relay with
  `get_mut()` for writes. Was creating two instances, risking buffered data loss.
- **plasma_dispersion verified**: Sprint 40 dual gate `gpu+domain-lattice` confirmed
  correct via `cargo check --features gpu --no-default-features`.
- **18/18 neuralSpring V131 shader absorption confirmed upstream**: Per-shader audit
  table in `SPRING_ABSORPTION.md`. All present as canonical `_f64.wgsl` with Rust
  integration. Provenance registry path fixed for `batch_ipr` (`special/` → `spectral/`).
  Count reconciliation: 29 (primalSpring total) = 18 candidates + 6 neuralSpring-specific.
- **Dependencies added**: `chacha20poly1305 0.10`, `hmac 0.12`, `sha2 0.10`, `base64ct 1.6`.

### Changed — Sprint 42 Phase 11: Runtime Extraction & Coverage (Apr 13 2026)

- **`tokio_block_on` extracted** from `device::test_pool` to `crate::runtime` module.
  Production code (pppm FFT sync wrappers, dispatch config GPU probe, benchmark device
  creation, test_harness semaphore acquire) no longer depends on a test utility module.
  `test_pool::tokio_block_on` delegates to `crate::runtime` for backward compat.
- **14 new GPU-free type validation tests**: non-string tensor IDs (matmul lhs/rhs),
  non-array shape (tensor.create, compute.dispatch), non-string op (compute.dispatch),
  string scalar (tensor.scale), string min (tensor.clamp), string modulus (fhe_ntt),
  non-array a (fhe_pointwise_mul), non-array data (math.sigmoid), empty data
  (stats.mean), n=0 (rng.uniform), float n_choices (activation.hick), non-array ops
  (tensor.batch.submit).
- **4,393 tests pass** (up from 4,379), all quality gates green.

### Changed — Sprint 42 Phase 10: BC-09 Docker TCP Bind (Apr 13 2026)

- **BC-09 resolved**: `--port` previously hardcoded `127.0.0.1` as the bind host,
  bypassing `BARRACUDA_IPC_HOST`. New `resolve_bind_host()` function in `transport.rs`
  checks the env var first, falling back to `127.0.0.1`. Both binary call sites updated.
  Docker containers can now `BARRACUDA_IPC_HOST=0.0.0.0 barracuda server --port 9000`
  for cross-container TCP access. Secure default preserved.
- **2 new tests**: `resolve_bind_host_returns_valid_ip`, `resolve_bind_host_fallback_matches_default`.
- **4,379 tests pass**, all quality gates green.

### Changed — Sprint 42 Phase 9: Dead Code Removal & Coverage Expansion (Apr 13 2026)

- **Dead code removal**: 5 functions removed from `WgpuDevice` — `quota_deallocate`,
  `new_calibrated`, `submit_and_poll`, `dispatch_semaphore_timeout`,
  `try_acquire_timeout` — all had zero call sites anywhere in the workspace.
  `submit_and_poll` removal cascaded to its only consumers (timeout + semaphore helpers).
  Stale doc references in `buffers.rs` updated.
- **6 new GPU-free coverage tests**: `stats_std_dev` with 0/1 data points (INTERNAL_ERROR
  path), `noise_perlin3d` missing x-only / y-only, `compute_dispatch` with numeric
  `tensor_id` (non-string) and empty string op.
- **4,377 tests pass** (up from 4,371), all quality gates green.

### Changed — Sprint 42 Phase 8: Deep Debt Continuation (Apr 13 2026)

- **Hardcode elimination**: Duplicated `"127.0.0.1"` literals in `bin/barracuda.rs` replaced
  with `transport::DEFAULT_BIND_HOST` (promoted from `const` to `pub const` for binary access).
  Single source of truth for the default bind address.
- **Batch pre-validation elevated**: `scale` requires `scalar`, `layer_norm` requires
  `feature_size`, `reshape` requires `shape` — all three checks moved into
  `validate_batch_ops` pre-validation (runs before device availability check). Callers now
  get `INVALID_PARAMS` (-32602) instead of `INTERNAL_ERROR` (-32603) when GPU is unavailable.
- **Dead code removal**: `NagaExecError::NotCompute` variant removed — was defined but never
  constructed anywhere in the workspace. Cleans the error surface.
- **3 new batch validation tests** covering the elevated pre-validation paths.
- **4,371 tests pass** (up from 4,368), all quality gates green.

### Changed — Sprint 42 Phase 7: Deep Debt Continuation (Apr 13 2026)

- **Safe cast evolution**: `data_arr.len() as u64` in `validate_batch_ops` evolved to
  `u64::try_from(data_arr.len()).unwrap_or(u64::MAX)` — eliminates the last uncovered
  truncation cast in barracuda-core production code.
- **Version alignment**: Path-dependency versions aligned to 0.3.12 (barracuda-core→barracuda
  was 0.3.11, barracuda→barracuda-spirv was 0.3.6).
- **Visibility tightening**: `REGISTERED_METHODS`, `normalize_method`,
  `provided_capability_groups` narrowed from `pub` to `pub(crate)` (no external consumers).
- **2 new JSON-RPC FHE degree overflow tests**: `fhe.ntt` and `fhe.pointwise_mul` with
  `degree > u32::MAX` — validates `usize::try_from` / `u32::try_from` error paths on the
  JSON-RPC side (tarpc side covered in Phase 6).
- **4,368 tests pass** (up from 4,366), all quality gates green.

### Changed — Sprint 42 Phase 6: Deep Debt Continuation (Apr 13 2026)

- **8 new coverage tests**: `identity_get` tarpc handler, FHE NTT/pointwise-mul `degree > u32::MAX`
  overflow validation, `has_sovereign_dispatch` / `compute_device` unit coverage,
  `health_readiness` after `start()`, and leading-whitespace JSON-RPC batch edge case.
- **Stale lint expectation removed**: `#![expect(clippy::unused_async)]` at crate level was
  unfulfilled — all async fns now genuinely await. Lint housekeeping keeps the attribute
  surface honest.
- **4,366 tests pass** (up from 4,358), all quality gates green (fmt, clippy -D warnings,
  doc, deny, nextest).

### Changed — Sprint 42 Phase 5: Deep Debt Continuation (Apr 13 2026)

- **`NagaExecError::Overflow` variant**: New typed error for numeric overflow in naga-exec
  runtime. Workgroup size product (`wg_size[0] * wg_size[1] * wg_size[2]`) in
  `dispatch_workgroup_barrier_aware` now uses `u64::checked_mul` chain with
  `usize::try_from` instead of unchecked `u32 * u32 * u32 as usize`. Prevents silent
  overflow on 32-bit platforms and catches pathological workgroup sizes.
- **15 new tensor IPC handler tests**: Coverage expanded for 5 previously untested handlers
  (`tensor.add`, `tensor.scale`, `tensor.clamp`, `tensor.reduce`, `tensor.sigmoid`).
  Tests cover missing parameter validation, tensor-not-found branches, and variant-specific
  paths (scalar add vs tensor-tensor add). All 31 IPC handlers now have targeted test coverage.
- **4,358 tests pass** (up from 4,343), all quality gates green (fmt, clippy -D warnings,
  doc, deny, nextest).

### Fixed — Sprint 42 Phase 4: LD-10 BTSP legacy client request drop (Apr 13 2026)

- **LD-10 resolved**: When `FAMILY_ID` was set in NUCLEUS, the BTSP handshake guard read the
  first line from the stream looking for a `ClientHello`. Plain JSON-RPC clients had their
  first request consumed and silently dropped — the guard returned `Degraded` (accepted) but
  the request was lost. Fix: `BtspOutcome::Degraded` now carries the consumed line.
  `handle_connection` replays it before entering the normal line-reading loop. `dispatch_line`
  helper extracted for DRY single/batch dispatch shared between replay and stream paths.
- **Both UDS and TCP paths fixed**: `serve_unix` and `serve_tcp_listener` accept loops both
  extract `consumed_line()` from the guard outcome and pass it to `handle_connection` as the
  `replay` parameter.
- **Malformed-JSON first line handled**: When the BTSP guard reads a first line that isn't
  valid JSON, it now returns `ClientLegacy` with the consumed line (was `Protocol` error
  without the line). The request is replayed to the JSON-RPC handler for proper `-32700`
  parse error response.

### Fixed — Sprint 42: LD-05 TCP AddrInUse on co-deployment (Apr 12 2026)

- **LD-05 fully resolved (phase 1 + phase 2)**: barraCuda can now start alongside ToadStool
  in the same NUCLEUS deployment. Phase 1 addressed the discovery file race (bind-before-write).
  Phase 2 eliminates the root cause: in UDS mode, `BARRACUDA_PORT` env var no longer triggers
  a TCP sidecar attempt. Only explicit `--port`/`--bind` CLI arguments cause a TCP bind when
  the primary transport is Unix domain sockets.
- **`IpcServer::try_bind_tcp`**: Validates TCP bind before returning the listener. Returns
  `None` with a warning on `AddrInUse` instead of propagating a fatal error.
- **`IpcServer::serve_tcp_listener`**: Accepts a pre-bound `TcpListener` — separates bind
  from serve so discovery file writes happen only after confirming the bind succeeded.
- **UDS-mode TCP isolation**: When running with UDS primary transport (default on Unix),
  the `BARRACUDA_PORT` env var is ignored. TCP sidecar only activates with explicit
  `--port` or `--bind`. Eliminates port collision class when co-deployed with ToadStool.
- **`serve_tarpc` graceful degradation**: On `AddrInUse`, logs a warning and returns
  `Ok(())` instead of propagating the error. The tarpc endpoint is optional and should
  not crash the binary when the port is occupied.
- **TCP-only fallback hardened**: Uses `try_bind_tcp` + `serve_tcp_listener` pattern
  instead of raw `serve_tcp`. Provides explicit error guidance on port conflicts.

### Changed — Sprint 42: Composition Elevation & Deep Debt Evolution (Apr 12 2026)

- **tensor.* response schema standardized**: All tensor-producing methods return consistent
  `{status, result_id, shape, elements}`. Scalar-producing methods (`tensor.reduce`) return
  `{status, value, op}`. Eliminates ambiguity for primalSpring's typed extractors
  (`call_extract_f64`, `call_extract_vec_f64`).
- **`tensor.batch.submit` IPC method**: Fused multi-op pipeline over JSON-RPC wrapping
  `TensorSession`. Supports create/add/mul/fma/scale/matmul/relu/gelu/softmax/layer_norm/
  reshape/readback ops in a single GPU submission. Wire contract documented in
  `specs/TENSOR_WIRE_CONTRACT.md`. 32 registered IPC methods (was 31).
- **`BarraCudaPrimal::device()` returns `Arc<WgpuDevice>`**: Evolved from returning a
  deep-cloned `WgpuDevice` to a cheap `Arc` refcount bump. Eliminated 6+ unnecessary
  WgpuDevice deep-clones across IPC handlers (tensor, batch, FHE, compute, health, rpc).
- **Smart refactor — sovereign discovery**: `sovereign_device.rs` (758→676 lines) with
  capability-based dispatch discovery extracted to `sovereign_discovery.rs` (91 lines).
- **Smart refactor — PCIe probe**: `transfer.rs` (748→610 lines) with Linux sysfs PCIe
  probing extracted to `pcie_probe.rs` (149 lines). Imperative push loop evolved to
  functional `filter_map().collect()`.
- **Showcase hardcoding evolved**: `/tmp/ecoPrimals` fallback → env-driven
  (`XDG_RUNTIME_DIR`/`TMPDIR`/`ECOPRIMALS_DISCOVERY_DIR`). `toadstool` string detection
  → capability-based manifest scanning (`has_capability()` checks `compute.dispatch` /
  `hardware.profile` in JSON manifests).
- **Idiomatic Rust evolution**: `Tensor::Display` `if let Some` → `as_deref().unwrap_or()`.
  NUMA check simplified via `u32::try_from`. `TensorSession::with_device()` used in batch
  handler (avoids double-clone).
- 10 new `tensor.batch.submit` tests (error paths, dispatch routing).

### Changed — Sprint 42 Phase 2: Deep Debt Cleanup & Evolution (Apr 12 2026)

- **`BatchError` typed error**: `validate_batch_ops` and all batch helper functions evolved
  from `Result<_, String>` to `Result<_, BatchError>` — maintains zero-`Result<T, String>`
  invariant in production code.
- **`.expect("validated above")` eliminated**: 2 `.expect()` calls in batch handler replaced
  with safe `let-else` patterns and explicit error responses. `unreachable!` replaced with
  explicit unknown-op error.
- **`with_device(Arc<WgpuDevice>)` constructors**: Added to 8 types — `TensorSession`,
  `ComputeGraph`, `AsyncReadback`, `BatchedRK4F64`, `TreeInferenceGpu`, `SmithWatermanGpu`,
  `FelsensteinGpu`, `GillespieGpu`. `new(&WgpuDevice)` now delegates to `with_device` (DRY).
  Callers with existing `Arc<WgpuDevice>` avoid unnecessary clone.
- **Precision preambles extraction**: `shaders/precision/mod.rs` smart-refactored from 722 to
  409 lines. 315 lines of WGSL operation preamble constants (10 `OP_PREAMBLE_*` + `DF64_PACK_UNPACK`)
  extracted to `preambles.rs` submodule.
- **Lanczos iterator evolution**: Index loops (`for i in 0..pairs.len()`) evolved to idiomatic
  `pairs.iter().enumerate()` with destructured tuple access.
- **Broken intra-doc link fixed**: `try_bind_tcp` → `IpcServer::try_bind_tcp` in
  `serve_tcp_listener` doc comment — zero doc warnings.
- 6 new batch validation edge-case tests (missing op field, missing shape, missing binary
  operands, missing scale input, FMA missing operand, create without shape).
- 2 new `try_bind_tcp` tests (free port bind succeeds, AddrInUse returns None).
- 4,303 tests pass, all quality gates green (fmt, clippy, doc zero warnings, deny, nextest).

### Changed — Sprint 42 Phase 3: Deep Debt Continuation (Apr 12 2026)

- **Smart refactor — naga-exec invocation**: `invocation.rs` (754→445 lines) — memory
  operations (load/store/atomic/buffer) extracted to `memory.rs` (330 lines). Indexed
  loop in `load_pointer` evolved to iterator. `get_value`, `resolve_binding` promoted to
  `pub(crate)` for cross-module access. Unused `tracing::trace` import removed.
- **Smart refactor — wgpu submission pipeline**: `wgpu_device/mod.rs` (729→518 lines) —
  submit/poll infrastructure (poll_safe, submit_commands, poll_nonblocking, panic handling,
  submit_and_poll) extracted to `submission.rs` (213 lines). All production files now under
  600 lines.
- **`as usize` cast evolved**: `batch.rs` `feature_size` cast evolved from bare `as usize`
  to `usize::try_from` with typed `BatchError` on overflow.
- **Pre-existing clippy debt resolved**: `LN_2` approximation → `f32::consts::LN_2` in test.
  Shared test helpers get `#![allow(dead_code, reason)]` for cross-binary compilation.
- 36 new tests: 10 math/stats (sigmoid, log2, mean, std_dev, weighted_mean), 6 noise/rng
  (perlin2d, perlin3d, rng_uniform), 14 activation (fitts variants, hick variants),
  6 batch validation (layer_norm, reshape, softmax, gelu, matmul input alias).
- 4,341 tests pass, all quality gates green (fmt, clippy, doc zero warnings, deny, nextest).

### Changed — Sprint 41: BC-07 Full Wiring, BC-06 Documentation, TensorSession Migration Guide (Apr 11 2026)

- **BC-07 fully resolved**: `Auto::new()` returns `DiscoveredDevice` enum with 3-tier fallback
  (wgpu GPU → wgpu CPU → SovereignDevice IPC → Err). `BarraCudaPrimal` stores
  `DiscoveredDevice` instead of `WgpuDevice`. `Auto::new_wgpu()` convenience for code
  requiring local tensor buffers. IPC handlers report `sovereign_ipc` in capabilities/health.
- **BC-06 documented**: musl-static GPU constraint documented in README.md and CONTEXT.md with
  deployment matrix (glibc/musl/WASM × GPU/CPU-shader/Sovereign-IPC). Explains `dlopen` constraint.
- **TensorSession migration guide**: Published in BREAKING_CHANGES.md 0.3.12 section with full
  stable API surface table (20 public methods + 5 SessionTensor methods), code examples, and
  BatchGuard/TensorSession disambiguation for spring adoption.
- **Deep debt 11-axis audit**: Hardcoded primal names in production runtime evolved to
  capability-based language (`shader.compile` + `compute.dispatch` peers). All other axes clean.
- 4,251 tests pass, zero clippy warnings, all quality gates green.

### Changed — Sprint 40: primalSpring Gap Resolution & Deep Debt Overstep Cleanup (Apr 11 2026)

- **BC-07 partial**: SovereignDevice probed in fallback chain; `BarraCudaPrimal` detects
  sovereign IPC availability; `health_status()` reflects sovereign fallback.
- **BC-08 resolved**: `cpu-shader` feature now default-on. ecoBin binaries compute without wgpu.
- **plasma_dispersion feature-gate**: Corrected to `#[cfg(all(feature = "gpu", feature = "domain-lattice"))]`.
- **TensorSession stabilization**: `device::tensor_context::TensorSession` renamed to `BatchGuard`
  with `#[deprecated]` alias. `session::TensorSession` documented as stable API.
- **validation_harness.rs**: `Result<ShaderResult, String>` evolved to typed `BarracudaError`.
- **Zero println/eprintln**: 670+ calls removed from library src and integration tests.
- **FHE tests**: `Box<dyn Error>` evolved to typed `barracuda::error::Result<()>`.
- **Health ops**: `eprintln!` evolved to `tracing::warn!`.
- 68 files changed, zero clippy warnings, all quality gates green.

## [0.3.11] — 2026-04-10

### Changed — Sprint 39: primalSpring Audit Remediation — BTSP Full Handshake, GPU Panic Fix, SIGSEGV Profiles (Apr 10 2026)

- **BTSP Phase 2 full handshake**: `guard_connection()` evolved from session-only guard to
  full 6-step X25519+HMAC challenge-response relay. Now takes `&mut stream`, reads
  `ClientHello` (with 2s timeout for legacy fallback), calls BearDog `btsp.session.create`
  with `client_ephemeral_pub`, relays `ServerHello`+challenge to client, reads
  `ChallengeResponse` HMAC proof, calls BearDog `btsp.session.verify`, relays
  `HandshakeComplete` with `session_id` + cipher. Legacy (non-BTSP) clients degrade
  gracefully on timeout. All three accept loops updated (`serve_unix`/`serve_tcp`/`serve_tarpc_unix`).
- **BC-GPU-PANIC fixed**: `Auto::new()` decoupled from `test_pool::get_test_device()` which
  panicked via `.expect()` when no adapter was available. Now tries `WgpuDevice::new()` →
  `WgpuDevice::new_cpu_relaxed()` → `Err`. `BarraCudaPrimal::start()` already handled `Err`
  with graceful degradation (health: Degraded, `capabilities.list` reflects reduced hardware).
  Server no longer panics on GPU-less machines.
- **fault_injection SIGSEGV profiles**: `gpu-serial` override (max-threads=1) added to `stress`
  and `gpu` nextest profiles — was missing, only `ci` and `default` had it. Chaos/fault tests
  now properly serialized across all profiles.
- **Musl-static rebuild**: Fresh binaries for both x86_64 (static-pie, 5.1MB) and aarch64
  (static, 4.0MB). plasmidBin metadata updated with checksums and sizes.
- 4,422 tests pass, all quality gates green: fmt, clippy, doc, deny.

### Changed — Sprint 38: Deep Debt — BTSP Phase 2, Capability-Based Discovery, Musl-Static & Idiom Sweep (Apr 9 2026)

- **BTSP Phase 2 guard**: New `btsp` module in `barracuda-core` implements connection
  authentication guard. `BtspOutcome` enum (DevMode/Authenticated/Degraded/Rejected) with
  `guard_connection()` async orchestration. Integrated into `serve_unix`, `serve_tcp`, and
  `serve_tarpc_unix` accept loops — every incoming connection passes through the BTSP guard.
- **Capability-based security discovery**: BearDog discovery evolved from hardcoded
  `beardog-core.json` filename to capability-domain pattern. New `SECURITY_DOMAIN = "crypto"`
  constant + `discover_by_capability()` scans all `*.json` discovery files for primals
  advertising `btsp.session.create`. Zero primal name literals in production code.
- **Typed error evolution**: `Box<dyn Error + Send + Sync>` in `create_btsp_session` evolved
  to typed `BarracudaCoreError::ipc()` — all IPC error paths now use the crate's error type.
- **`#[allow]` → `#[expect]`**: Last remaining `#[allow(unreachable_code)]` in `executor.rs`
  evolved to `#[expect(unreachable_code, reason = "...")]` with documented rationale.
- **Smart refactor**: `precision_brain.rs` test extraction (703 → 421 LOC production,
  282 LOC in `precision_brain_tests.rs` via `#[path]` attribute).
- **fault_injection SIGSEGV**: 4 additional GPU-intensive test binaries (`scientific_chaos_tests`,
  `fhe_fault_tests`, `hotspring_fault_special_tests`, `multi_device_integration`) serialized
  in `gpu-serial` nextest group and excluded from coverage profile.
- **Musl-static rebuild**: Fixed `x86_64-unknown-linux-musl` linker config (removed `musl-gcc`
  override causing dynamic linking SIGSEGV). Both x86_64 and aarch64 binaries now static-pie.
  `unreachable_code` warning in `detect_simd_width()` resolved for aarch64 target.
- **plasmidBin metadata**: Updated with fresh SHA-256 checksums and sizes for both targets.
- **Dependency audit**: All direct deps pure Rust. `cc`/`renderdoc-sys`/`linux-raw-sys` are
  transitive from wgpu/blake3 — no C code linked into binary. blake3 uses `pure` feature.
- **Coverage**: 70% line / 78% function overall. Core/IPC code >80%.
- 4 new BTSP integration tests. All quality gates green: fmt, clippy, doc, deny, 4,421 tests pass.

### Changed — Sprint 37: Deep Debt — Test Module Refactor & Code Cleanup (Apr 8 2026)

- **methods_tests.rs refactor**: Monolithic 951-line test file split into 6 domain-focused
  modules + hub (`methods_tests/mod.rs`): `registry_tests`, `primal_wire_tests`,
  `device_health_tests`, `dispatch_compute_tests`, `tensor_fhe_tests`, `comprehensive_tests`.
  Shared imports and `test_primal()` helper in hub. Largest module 193 lines.
- **buffer_test.rs cleanup**: Removed 6 `println!` calls from test code in library `src/` path.
- **nadam_gpu.rs cleanup**: Removed stale `// BEFORE: ...` evolution narrative comment.
- **force_interpolation.rs**: Indexed loop evolved to idiomatic `iter().zip()`.
- **12-axis deep debt audit**: Clean bill across all axes — zero `#[allow(`, zero
  `Result<T, String>` in production, zero TODOs/FIXMEs/HACKs in .rs, zero external C/FFI,
  zero files >800 lines, all error types on thiserror.
- All quality gates green: fmt, clippy, doc, 4,207 tests pass.

### Changed — Sprint 36: Domain-Based Socket Naming & Flaky Test Serialization (Apr 8 2026)

- **Domain-based socket naming**: `barracuda.sock` → `math.sock`, `barracuda-{fid}.sock` →
  `math-{fid}.sock` per `PRIMAL_SELF_KNOWLEDGE_STANDARD.md` §3. Primals bind using their
  capability domain stem, not their primal name.
- **Legacy symlink**: `barracuda.sock → math.sock` created on startup, removed on shutdown,
  for backward compatibility with consumers using identity-based discovery.
- **`PRIMAL_DOMAIN` constant**: New `"math"` constant in `lib.rs` for domain-based paths
  and the `domain` field in `identity.get` / `primal.capabilities` responses.
- **Domain field**: `"compute"` → `"math"` in `identity.get` and `primal.capabilities`
  JSON-RPC responses (matches plasmidBin metadata).
- **Flaky test serialization**: `three_springs_tests` added to `gpu-serial` nextest group
  to prevent Mesa llvmpipe SIGSEGV under concurrent GPU access (same mitigation as
  `fault_injection` and `fhe_chaos_tests`).
- All quality gates green: fmt, clippy, doc, 4,207 tests pass.

### Changed — Sprint 35: Deep Debt — Typed Errors, thiserror & Transport Refactor (Apr 8 2026)

- **`validate_insecure_guard`**: Evolved from `Result<(), String>` to typed
  `crate::error::Result<()>` returning `BarracudaCoreError::Lifecycle` — eliminates the
  last `Result<_, String>` in production code.
- **`PppmError`**: Manual `impl Display` + `impl Error` evolved to `#[derive(thiserror::Error)]`
  with `#[error(...)]` attributes on each variant.
- **`transport.rs` smart refactor**: 380-line `#[cfg(test)] mod tests` extracted to
  `transport_tests.rs` via `#[path]` attribute. Production file: 866 → 490 LOC.
- **12-axis deep debt audit**: Clean bill — zero production unsafe/unwrap/panic/println,
  zero `#[allow(`, zero TODO/FIXME, zero mocks in production, zero commented-out code,
  zero hardcoded primal routing, all files under 800 LOC, all deps pure Rust.
- All quality gates green: fmt, clippy (pedantic+nursery, `-D warnings`), doc, 4,207 tests pass.

### Changed — Sprint 34: BTSP Socket Naming & BIOMEOS_INSECURE Guard (Apr 8 2026)

- **GAP-MATRIX-12 resolved**: `FAMILY_ID` socket scoping with standard env var precedence
  (`BARRACUDA_FAMILY_ID` → `FAMILY_ID` → `BIOMEOS_FAMILY_ID` legacy). Socket becomes
  `barracuda-{family_id}.sock` when `FAMILY_ID` is set and non-default.
- **BIOMEOS_SOCKET_DIR**: New env var for socket directory override per
  `PRIMAL_SELF_KNOWLEDGE_STANDARD.md` §3. Falls back to `$XDG_RUNTIME_DIR/biomeos`.
- **BIOMEOS_INSECURE guard**: Primal refuses to start when both `FAMILY_ID` (non-default)
  and `BIOMEOS_INSECURE=1` are set. Per `BTSP_PROTOCOL_STANDARD.md` §Compliance.
- **GAP-MATRIX-06 resolved**: plasmidBin metadata updated to v0.3.11 with full capability
  manifest, Wire Standard L2, and Sprint 34 provenance.
- **20 new tests**: `btsp_socket_compliance.rs` integration test suite covering family ID
  resolution, socket dir resolution, insecure guard behavior, and socket path scoping.
- All quality gates green: fmt, clippy (pedantic+nursery, `-D warnings`), doc, 4,207 tests pass.

### Changed — Sprint 33: Wire Standard L2 Compliance (Apr 8 2026)

- **Wire Standard L2**: `capabilities.list` now returns the standard `{primal, version, methods}`
  envelope per `CAPABILITY_WIRE_STANDARD.md` v1.0. Response includes `provided_capabilities`
  grouping (derived from dispatch table), `consumed_capabilities`, `protocol`, `transport`.
- **identity.get**: New method returns `{primal, version, domain, license}` for biomeOS
  observability probes. Wired in both JSON-RPC dispatch and tarpc `BarraCudaService`.
- **Method count**: 30 → 31 (added `identity.get`).
- **Discovery module**: New `provided_capability_groups()` derives structured capability
  groups from `REGISTERED_METHODS` — zero hardcoded domain catalog.
- **13 new tests**: `identity.get` handler + dispatch, L2 envelope validation,
  `provided_capabilities` structure, methods↔REGISTERED_METHODS parity, discovery groups.
- All quality gates green: fmt, clippy (pedantic+nursery, `-D warnings`), doc, 4,187 tests pass.

### Changed — Sprint 32: Fault Injection SIGSEGV Resolution & Deep Debt Audit (Apr 7 2026)

- **SIGSEGV root cause fix**: Mesa llvmpipe within-process thread safety crashes in 3 fault
  injection tests resolved by serializing concurrent GPU readbacks in
  `fault_concurrent_tensor_access` and `test_concurrent_error_handling`, and bounding
  `fault_out_of_gpu_memory` allocation loop from 10,000 to 256 iterations (40GB→1GB max).
- **nextest coverage profile fix**: Replaced deprecated `exclude = true` override with
  `default-filter` syntax (nextest 0.9.99). Added `fhe_fault_injection_tests` and
  `scientific_fault_injection_tests` to `gpu-serial` groups across all profiles.
- **Clippy fixes**: Removed non-existent `clippy::needless_type_cast` lint expectation.
  Fixed protocol string inconsistency (`"jsonrpc-2.0"` → `"json-rpc-2.0"` in `PrimalInfo`).
  Removed 2 unfulfilled `#[expect(dead_code)]` on live functions in morse/yukawa tests.
  Added `large_stack_arrays = "allow"` to workspace lints for GPU compute test buffers.
- **12-axis deep debt audit**: Comprehensive scan confirms zero production unsafe/unwrap/expect/
  println/mocks/hardcoding/TODO/`#[allow(`/`Result<T,String>`/`Box<dyn Error>`/commented-out
  code. All files under 845 lines. All deps pure Rust.
- All quality gates green: fmt, clippy (pedantic+nursery, `-D warnings`), doc, tests
  (4,180 pass, 0 fail, 14 skipped via nextest CI profile).

### Changed — Sprint 31: Deep Debt Cleanup & Test Stability Hardening (Apr 5 2026)

- **Deprecated alias removal**: `CoralReefDevice` type alias removed — zero consumers,
  `SovereignDevice` is the canonical capability-based name since v0.3.6.
- **SpirvError thiserror evolution**: `barracuda-spirv` manual `Display`/`Error` impls
  replaced with `#[derive(thiserror::Error)]` — consistent with workspace error patterns.
- **Dead code reason accuracy**: 12 GPU API impl blocks updated from misleading
  "CPU reference path" to accurate "public API — exercised by tests, available to
  downstream consumers" reason strings.
- **Test stability hardening**: 6 additional SIGSEGV-prone integration test binaries
  (`batched_encoder_tests`, `fhe_fault_injection_tests`, `hotspring_fault_special_tests`,
  `cross_hardware_parity`, `multi_device_integration`, `pooling_tests`,
  `scientific_e2e_tests`, `scientific_fault_injection_tests`, `fhe_fault_tests`,
