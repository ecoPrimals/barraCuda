# REMAINING WORK — page 3 of 3

## Achieved (March 14, 2026 — Deep Debt Sprint 3: Lint Evolution & Refactoring)

### Lint Promotions
- **`missing_errors_doc`**: Promoted from allow to warn in both crates (zero violations)
- **`missing_panics_doc`**: Promoted from allow to warn in both crates (zero violations)
- **Cast lints**: Promoted `cast_possible_truncation`, `cast_sign_loss`,
  `cast_precision_loss`, `cast_lossless` from allow to warn in `barracuda-core`
  (zero violations — IPC crate is cast-safe)
- **`large_stack_frames`**: Documented as test framework artifact (3,466 test
  descriptors on stack), added allow with rationale
- **`suboptimal_flops`**: All test sites evolved to `mul_add()` with explicit
  type annotations. 424 library sites remain — allow with rationale (canonical
  math form `a*b + c` in scientific code, tracked for incremental evolution)

### Refactoring
- **`ode_bio/params.rs`** (774 → 7 files): Extracted into `params/` directory
  with `mod.rs` barrel + 6 domain-specific submodules (qs_biofilm, capacitor,
  cooperation, multi_signal, bistable, phage_defense). Each file ~100-130 lines.
- **RBF zero-copy**: `assemble_and_solve` evolved from `solution[..n].to_vec()` +
  `solution[n..].to_vec()` to `weights.split_off(n)` — eliminates 2 allocations.

### CI Evolution
- **Coverage 80% gate**: Now blocking (removed `continue-on-error`)
- **Chaos/fault tests**: Now blocking (removed `continue-on-error`)
- **Cross-compilation job**: Added `cross-compile` CI job checking x86_64-musl
  and aarch64-musl targets + banned C dep verification (ecoBin compliance)

### Cleanup
- **Dead `ring` config**: Removed `[[licenses.clarify]]` for `ring` from
  `deny.toml` — crate not in dependency tree
- **WGSL comment**: Evolved `batched_bisection_f64.wgsl` "hardcoded to BCS"
  comment to reflect multi-entry-point design

### Quality Gates — All Green
- `cargo fmt --check`: Pass
- `cargo clippy --workspace --all-targets -- -D warnings`: Pass (zero warnings)
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: Pass
- `cargo deny check`: Pass (advisories, bans, licenses, sources)

---

## Remaining Work

### P1 — Immediate

#### DF64 NVK End-to-End Verification
- **CPU-side naga validation PASSED** (5/5 NAK pattern tests): Yukawa compound
  assignments, comparisons, full force kernel, CG solver, cell-list patterns
- **GPU dispatch blocked**: Pop!_OS Mesa 25.1.5 does not ship NVK (`libvulkan_nouveau.so`
  absent). Must build Mesa from source with `-Dvulkan-drivers=nouveau` — all prerequisites
  except `libclang-15-dev`, `meson`, `python3-mako`, `glslang-tools` are present
- **Handoff written**: `hotSpring/wateringHole/handoffs/HOTSPRING_BACKEND_ANALYSIS_GLOWPLUG_SWAP_VALIDATION_MAR17_2026.md`
  contains full system survey, glowplug live validation, and step-by-step swap test plan
- **Glowplug confirmed live**: Both Titan V GPUs healthy (9/9 domains, VRAM alive, D0),
  prior boot journal shows successful autonomous nouveau swap in ~4.5s round-trip
- **nouveau kernel module present**: `/lib/modules/6.17.9/kernel/drivers/gpu/drm/nouveau/nouveau.ko`
- Next: hotSpring builds NVK locally, validates glowplug swap, runs DF64 on real NVK hardware
- Probe-aware `fp64_strategy()` is in place for auto-fallback

#### ~~GB206 (RTX 5060) Driver Profile Gap~~ — Done (Sprint 10)
- `GpuArch::Blackwell` added with full driver profile: SM100 target, 256 workgroup,
  Throttled FP64 rate, 8-cycle DFMA latency model, coralReef `sm_100` target

#### coralReef Sovereign Compiler Evolution
- coralReef is the unified primal compiler and driver for all GPU targets
- Eventually coralReef will also serve as the Rust compiler for the ecosystem
- See `ecoPrimals/wateringHole/SOVEREIGN_COMPUTE_EVOLUTION.md` Level 2-3

#### coralReef Phase 10 — Verified
- IPC method names evolved to semantic naming (`shader.compile.*`) per wateringHole standard
- `shader.compile.capabilities` endpoint added (preferred over health-embedded arch list)
- AMD RDNA2/RDNA3/CDNA2 architecture mappings added (`gfx1030`, `gfx1100`, `gfx90a`)
- Backward-compat fallback retained for pre-Phase 10 coralReef instances
- Discovery scans for `shader.compile` capability (Phase 10) with `shader_compiler` fallback

### P1.5 — Sovereign Pipeline Wiring (Cross-Primal IPC Completion)

Per ludoSpring's outside audit (`SOVEREIGN_COMPUTE_TRIO_OUTSIDE_AUDIT_GAP_ANALYSIS`),
the cross-primal IPC chain has three missing pieces (~450 LOC total):

| Item | Status | Detail |
|------|--------|--------|
| Discover toadStool | **Done** | Capability scan for `compute.dispatch` |
| Send binary | **Done** | `submit_dispatch()` JSON-RPC |
| Buffer bindings in payload | **Done** | `IpcBufferBinding` struct + `submit_dispatch()` (Sprint 10) |
| Readback (`compute.dispatch.result`) | **Planned** | toadStool returns output buffers to barraCuda |
| Live compile (compile-on-dispatch) | **Planned** | Compile + dispatch in single IPC round-trip |

When complete: `Spring → barraCuda.dispatch(wgsl, inputs, outputs) → coralReef compile →
toadStool dispatch → GPU → results → Spring`. Three JSON-RPC hops, fully sovereign.

### P1.5 — Fixed-Function Dispatch Ops (Level 3 — Silicon Exploitation)

Per ludoSpring V24's `GPU_FIXED_FUNCTION_SCIENCE_REPURPOSING` guidance, each hardware
unit on the GPU die becomes a barraCuda dispatch op. Springs see abstract math;
coralReef emits pipeline state; toadStool routes to hardware.

| Op | Hardware Unit | Science Use | Projected Speedup |
|----|--------------|-------------|-------------------|
| `math.linalg.matmul_tensor` | Tensor cores (MMA) | Dense matmul, Gram, conv | 2-4x (FP16/TF32/BF16) |
| `math.spatial.neighbor_rt` | RT cores (BVH) | Neighbor finding, SPH, acoustic | 100-1000x |
| `math.spatial.voronoi_zbuffer` | Z-buffer | Distance fields, Voronoi | 100x |
| `math.lookup.potential_tmu` | TMU (texture units) | Function tables (PDF, potential) | Hardware interp |
| `math.reduce.scatter_rop` | ROPs (blend) | Force accumulation | Scatter-add w/o atomics |

**Portability ladder** (wateringHole):
- Level 0-2: Done (Python → Rust → WGSL)
- **Level 3**: Portable across hardware units ON the GPU die (next frontier)
- Level 4: Portable across CPU/GPU/NPU/FPGA (toadStool orchestrates)

### P2 — Near-term

#### Precision Tiers Evolution (Full Ladder — Tensor Core Unlock)
- See `specs/PRECISION_TIERS_SPECIFICATION.md` for the complete 15-tier
  precision architecture from Binary (1-bit) to DF128 (~104-bit mantissa)
- **Phase 1 — FP16**: Enable `SHADER_F16` detection, native `f16` op_preamble,
  emulated fallback via `pack2x16float`/`unpack2x16float`, tolerance tier
- **Phase 2 — BF16**: u32 bit-manipulation pack/unpack, ML training support
- **Phase 3 — DF128**: `df128_core.wgsl` (port of `df64_core.wgsl` to f64 base),
  `df128_transcendentals.wgsl`, `df128_rewrite` pass, MPFR reference tables
- **Phase 4 — QF128**: Bailey quad-double on f32 (universal, no f64 HW needed),
  renormalization cascade, consumer GPU support
- **Phase 5 — FP8**: E4M3/E5M2 pack/unpack, GEMV with on-the-fly dequantization
- **Phase 6 — INT2/Binary**: Ternary networks, XNOR+popcount dot product
- **Phase 7 — K-quant**: Q2_K through Q6_K super-block formats (GGML parity)

#### Test Coverage to 90%
- Current: 4,393+ tests (nextest CI profile), ~80% coverage blocking
  (lib + integration; up from 3,659 in Sprint 15)
- Sprint 15 fixed substrate test failure, expanded error detection tests
- Sprint 14 expanded DeviceCapabilities, coral_compiler, ODE params, substrate coverage
- Sprint 13 expanded barracuda-core coverage: rpc.rs 7%→66%, primal.rs 0%→92%
- CI 80% gate now blocking (Sprint 3); 90% stretch still `continue-on-error`
- Coverage gaps: `surrogate/rbf` (16% — f64 GPU paths), `surrogate/adaptive`
  (27%), `stats/evolution` (59% — GPU `KimuraGpu` behind feature gate),
  `stats/jackknife` (64% — GPU `JackknifeMeanGpu` behind feature gate),
  `bin/barracuda.rs` (0% — binary entry point), `ipc/methods/fhe.rs` (4% — GPU-gated)
- 90% target requires real f64 GPU hardware (discrete Nvidia/AMD with f64 shaders)
- barracuda-core IPC methods (compute/fhe/tensor) require GPU for non-error paths
- GPU_TEST_TIMEOUT (60s) prevents hangs; coordination harness with
  coralReef + toadStool needed for efficient shader-on-GPU testing

#### Kokkos Validation
- Document `sarkas_gpu` validation results
- Extract PPPM shader performance numbers
- Run GPU benchmarks on matching hardware, publish comparison data
- Gap currently 3.7× (down from 27×); remaining gap is dispatch overhead

#### WGSL Optimizer Annotation Coverage
- Expand `@ilp_region` / `@unroll_hint` annotations across science shaders
- Architecture-specific ILP optimization benefits all backends now

### P3 — Medium-term

#### Pipeline Cache Re-enable
- When wgpu provides a safe `create_pipeline_cache` API, re-enable
- Field + accessor preserved in `WgpuDevice`; `make_pipeline_cache`
  returns `None` until then
- Track wgpu upstream for safe API evolution

#### Multi-GPU Dispatch
- Evolve GpuView to span multiple devices
- Automatic work distribution across primary/secondary adapters

#### Shader Hot-reload
- File watcher for `.wgsl` files during development
- Automatic recompilation through sovereign pipeline

#### Zero-copy Evolution
- Pre-allocated buffers for `domain_ops.rs` GPU upload conversions (f64→f32).
  Note: `Arc<WgpuDevice>` clones are O(1) ref-count bumps; GPU readback copies
  are inherent to GPU→CPU transfer.
- LSTM `forward()` returns `hidden.clone()` — inherent: state must persist
  for subsequent sequence steps. Could evolve to `&[f64]` return if API permits.
- ~~RBF `assemble_and_solve` solution slicing~~ Done (Mar 14): `split_off`

### P4 — Long-term (Sovereign Compute)

See `SOVEREIGN_PIPELINE_TRACKER.md` for the full sovereign pipeline tracker
including cross-primal dependencies, libc/musl → rustix evolution, and
cross-compilation target matrix.

#### barraCuda's Layer 1 Contribution
barraCuda owns the math. Its remaining long-term contributions to the
sovereign compute stack:

| Item | Description | Depends On |
|------|-------------|------------|
| naga IR optimisations | Deeper FMA patterns, loop unrolling at IR level | naga upstream or fork |
| WGSL → ISA direct path | Bypass SPIR-V entirely for known hardware | coralReef Level 3 |
| CPU shader interpreter | Execute WGSL on CPU without GPU driver | naga + cranelift or custom |
| WebGPU browser target | Compile barraCuda shaders for browser via wasm-pack | wgpu WebGPU backend |
| Distributed compute | Cross-node GPU dispatch via primal-to-primal IPC | songBird + toadStool |

#### Cross-Primal Integration
barraCuda solves the math. coralReef solves the compiler. toadStool solves the
hardware. Each primal contributes its portion to a stable solution:

```
barraCuda (Layer 1 — WHAT to compute)
    WGSL shaders → naga IR → optimise → WGSL
    Zero unsafe, zero C deps, all backends
    ↓
coralReef (Layer 2-3 — HOW to compile) — Phase 10
    SPIR-V/WGSL → native GPU binary (SASS, RDNA2+)
    shader.compile.* semantic IPC, 856 tests
    ↓
toadStool (Layer 3-4 — WHERE to run)
    Hardware discovery, GPU driver, DMA, dispatch
    Vulkan FFI → evolves to coralDriver (pure Rust)
    ↓
Hardware (any GPU, CPU, NPU, Android ARM)
```

---

## C Dependency Chain Status

**barraCuda**: Zero application C deps. Zero unsafe.

Transitive C boundaries (all via wgpu/tokio, not barraCuda code):

| Boundary | Type | Evolves Via |
|----------|------|------------|
| `ash` → `libvulkan.so` | GPU driver FFI | coralReef/toadStool sovereign driver |
| `renderdoc-sys` | Debug capture | Feature-gate out of wgpu |
| `libc` (mio, signal, getrandom) | Kernel ABI (syscalls) | rustix Phase 1-2, then Rust std Phase 3 |

**blake3**: Already pure Rust (`pure` feature flag).

See `SOVEREIGN_PIPELINE_TRACKER.md` for the full libc → rustix evolution
path and cross-compilation target matrix.

---

## Quality Gates — All Green

| Gate | Status | Command |
|------|--------|---------|
| Format | Pass | `cargo fmt --check` |
| Clippy | Pass (zero warnings, `-D warnings`) | `cargo clippy --workspace --all-targets -- -D warnings` |
| Rustdoc | Pass (zero warnings) | `cargo doc --workspace --no-deps` |
| Deny | Pass (advisories, bans, licenses, sources) | `cargo deny check` |
| Tests | 4,303 pass / 0 fail / 14 skip | `cargo nextest run --workspace --profile ci` |
| Check (no GPU) | Pass | `cargo check --no-default-features` |
| Check (GPU only) | Pass | `cargo check --no-default-features --features gpu` |
| Check (all) | Pass | `cargo check` |

---

## References

- `SOVEREIGN_PIPELINE_TRACKER.md` — sovereign pipeline tracker (P0 blocker, libc evolution, cross-primal deps)
- `STATUS.md` — current grade (A+)
- `WHATS_NEXT.md` — prioritised work items + C dependency evolution map
- `CONVENTIONS.md` — coding standards
- `specs/BARRACUDA_SPECIFICATION.md` — crate architecture
- `specs/PRECISION_TIERS_SPECIFICATION.md` — full precision ladder (Binary to DF128)
- `specs/ARCHITECTURE_DEMARCATION.md` — primal ownership boundaries
- `ecoPrimals/wateringHole/SOVEREIGN_COMPUTE_EVOLUTION.md` — full stack evolution plan
- `ecoPrimals/wateringHole/PURE_RUST_SOVEREIGN_STACK_GUIDANCE.md` — coralReef Layer 2-4 guidance

### Cross-Primal Handoffs Absorbed (Mar 5-7, 2026)

- **coralReef Phase 10 Iter 6** (Mar 7): semantic `shader.compile.*` IPC, AMD RDNA2+, 856 tests
- **toadStool S128-S130** (Mar 6-7): PrecisionRoutingAdvice, coralReef proxy, cross-spring provenance, C dep removal
- **wateringHole groundSpring** (Mar 5-7): rewiring guidance, precision evolution, coralReef integration contracts
