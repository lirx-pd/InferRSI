# GPU S1 screening

GPU S1 estimates the cost of a candidate on the CPU before service evaluation.
It is advisory. The evaluator still decides which checks run, whether a round
passes, and which candidate becomes the comparison parent.

## Activation

GPU S1 uses the open-source `GenZ-LLM-Analyzer` (`genz-llm`) theoretical model
as its base physics engine, layered with InferRSI baseline calibration and
online RSI evolution. Install the optional extra to enable it:

```sh
pip install 'inferrsi[gpu-s1]'
```

If the `gpu-s1` extra is not installed, GPU S1 checks the environment and skips
cleanly (`status: "skipped"`, `reason: "missing_gpu_s1_extra"`), matching MindIE
NPU S1 behavior without blocking the campaign.

A supported vLLM service can use the default, L0 or multistage pre-check.
The estimator reads the active stage's conditions, hardware profile and
`serve_args`. A disaggregated deployment uses separate prefill and decode
parallel groups. A plain CUDA runtime without a vLLM profile requires opt-in.

Model dimensions come from `effective_config.model_path/config.json` when
available, or from a built-in preset. If the SKU is missing, the report labels
the hardware `generic` and uses median rates from the built-in devices. This
mode makes no VRAM capacity prediction. Specify the SKU for hardware-specific
estimates. Unknown models need a local configuration.

Set `"gpu_screening": {"enabled": false}` to disable S1. A partial override in
`evaluation.json` can supply a SKU, a relative noise threshold and trusted
absolute paths to local hardware or model specifications.

```json
{
  "gpu_screening": {
    "sku": "H100 PCIe",
    "noise": 0.03,
    "hf_config_path": "/models/my-model/config.json"
  }
}
```

The optional `custom_hw_path` and `hf_config_path` inputs must be regular files
without symlink components and at most 1 MiB each. Candidate entries below are
relative to the retained candidate trees.

## What a round compares

| Input | Behavior |
| --- | --- |
| C1 · `deployment.entry` | Compare JSON settings for block size, memory utilization, KV dtype, CUDA graphs, eager execution, capture sizes and quantization. Candidate JSON cannot select host paths or commands. |
| C2 · `window` | Replay both schedulers in the artifact sandbox with the same requests, pricing each deployment separately. The original baseline uses `parent_batches`. Missing shapes yield unknown advice. |
| C3 · Python sources | Compare the retained parent and candidate, including files reverted to the original baseline. Use `graph.entry`, `graph.entries` and optional `graph.entrypoint` to narrow the comparison. Static analysis counts explicit operations in changed methods and examines both sides of dynamic branches. It cannot determine branch frequency. |
| C4 · `kernel.entry` or a changed `.ptxas` file | Compare compiler resource summaries, including registers and spills. These counts alone give no latency verdict. |

S1 never imports candidate model code or compiles a kernel. Python sources
are limited to 2 MiB per file and scheduler artifacts to 64 KiB. Missing
evidence, a failed sandbox preflight or an exhausted budget cannot reject a
candidate. A cold retry can replace a hot prediction for the same attempt.

## Calibration and accounting

After cleanup and assessment, the manager updates the private model under the
session lock. A baseline or reference refresh uses the selected reference run.
Calibration accepts bound step samples, explicit `bucket_steps` or `metric_steps`,
and recognized TTFT or TPOT measurements with time units. S4 text matrix
latencies approximate per-step costs. Verified Kineto device operators supply
hotspot shares. The estimator weights recent anchors on the selected lineage
more heavily and holds out whole step shapes for validation.

Each measured anchor retains the uncalibrated cost components and graph mode of
the deployment that ran it. On loading older checkpoints, S1 retains the fitted
profile and excludes historical anchors whose deployment cannot be recovered.

For text matrices without explicit steps, the estimator fills and drains a
decode pool in request order up to the configured concurrency. It approximates
saturated traffic and uses midpoint contexts between completions. Bucket TPOT
anchors use the most frequent decode shape for that bucket. A prefill window
whose tiles identify every matrix request by its one-based `prompt` ordinal
also estimates waiting and decode time. Other windows retain device elapsed
time as their objective. These estimates do not reconstruct measured queue traces.

A round contributes at most one S4 observation against the original prediction.
S3 is retained for comparison only. Quality failures, unverified cleanup and
inconclusive results do not train the model. A verified performance regression
can still teach it. Both the physical model and recursive least squares use
microseconds per layer for edits including `item` and `synchronize`. Graph
breaks are charged once per step. Configuration and scheduler comparisons use
one recency-weighted ridge fit of log latency residuals per session scope.
It uses contrasts in latency, service time, blocking, chunk size, graph coverage
and padding, with a drift term for the current parent. Each prediction is
scored before its measurement can enter the fit. A lower recent absolute error
can select the corrected point estimate. Directional advice also requires
no increase in false regressions and no decrease in rank correlation.
Graph edits keep their separate per-operation recursive least squares model.
If estimated savings exceed 95% of the parent latency, S1 falls back to the
physical estimate and widens the interval.

With this checkout installed, inspect a session's private predictions, model
progress and amortized costs under `.private/gpu_s1/` using

```sh
python -I trace/gpu_screening/account.py SESSION_DIRECTORY
```

## Optional preparation

To freeze explicit shapes or an initial calibration before starting a session,
supply a case with `model`, `sku`, `tp`, positive `reuse` and a nonempty `steps`
array. With a timing history, the helper precomputes costs within its budget.
Without history, the round prices the shapes in process as needed.

```sh
python -I trace/gpu_screening/prepare.py evaluation.json case.json prepared.json
```

Regenerate older settings that used a deferred Python worker. Private adaptive
state uses schema 2. Use the original frozen runtime for existing sessions.
