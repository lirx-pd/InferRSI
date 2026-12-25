# Adaptive CPU-only GPU S1 Screening

InferRSI bundles a generic, pure-stdlib GPU S1 performance estimator
(`inferrsi.harness.executor.serving.gpu_s1`) that activates automatically on GPU/CUDA
serving campaigns with **no manual preparation step**.

## Lifecycle

1. **`inferrsi session start`**: Standard GPU `evaluation.json` works out of the box
   (no `gpu_screening` block required). Built-in GPU SKUs (`L4`, `L20`, `L20X`, `L40S`,
   `RTX_4060`, `RTX_4060_Laptop`, `RTX_4090`, `A100_40G`, `A100_80G`, `H100_SXM`,
   `H100_PCIE`, `H200_SXM`, `H20`, `H800_SXM`, `B200_SXM`) and standard HuggingFace
   `config.json` specs provide the initial physics prior.
   - To disable on a GPU campaign: set `"gpu_screening": {"enabled": false}`.
   - To override thresholds or custom paths: pass a partial `"gpu_screening"` object
     (e.g., `{"noise": 0.05, "custom_hw_path": "...", "hf_config_path": "..."}`).
2. **`inferrsi session baseline`** (and `refresh-references`): When the baseline settles
   with `PASS`, `_gpu_s1.calibrate_from_baseline` automatically calibrates the generic
   base model from baseline measurements (`step_anchors`, `s4_e2e_ms`, `ttft_ms`/`tpot_ms`,
   or primary latency metric) plus any baseline Kineto hotspot shares, and persists the
   initial calibrated state under `.private/gpu_s1/adaptive/`.
3. **`inferrsi session round`**:
   - Before/alongside evaluation, `_gpu_s1` runs CPU-only code-aware screening across
     C1 (config/deployment), C2 (sandboxed scheduler window), C3 (automatic AST diff of
     changed Python files), and C4 (kernel artifacts) through `AdaptiveS1Engine`.
   - Every measured S3 preview or S4 formal run updates:
     - **L1**: Lineage/recency-weighted physics re-anchoring, Kineto Amdahl refresh,
       and mode-partitioned RLS micro-cost posteriors (`launch`, `clone`, `copy_into`,
       `split_norm`, `split_silu`, `item`, `synchronize`, `graph_break`).
     - **L2**: Per-track Physics-Prior Gaussian Process (`config`, `scheduler`, `graph`,
       `kernel`, `hybrid`) with distance-aware epistemic uncertainty.
     - **L3**: Multi-fidelity S3->S4 calibration bridge and empirical effect memory.
     - **L4**: Conservative LCB interval pruning, Adaptive Conformal Inference (ACI)
       safety quantile, deterministic borderline shadow audit sampling (IPW), and an
       online multi-expert rolling router with automatic fallback to refreshed physics.
   - When a candidate is promoted (`selected=True`), `_gpu_s1.record_settlement` advances
     the lineage head, bumps `regime_epoch`, widens ACI safely, and refreshes the physics
     prior around the new parent.
4. **Inspect accuracy trajectory and budget**:
   ```sh
   python -I trace/gpu_screening/account.py SESSION_DIRECTORY
   ```
