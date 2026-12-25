"""Single-source PyTorch trace worker staged inside the read-only bwrap work directory."""

import json
import os
import resource
import sys


def main() -> None:
    sys.path.insert(0, "/work")
    from trace_lib.graph_diff import analyze_torch_callable

    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    output = os.dup(1)
    os.dup2(2, 1)
    try:
        import torch

        job = json.load(sys.stdin)
        dtype = {1: torch.int8, 2: torch.bfloat16, 4: torch.float32, 8: torch.float64}[
            job["dtype_bytes"]
        ]
        namespace = {}
        exec(compile(job["source"], "<graph_diff>", "exec"), namespace)
        target = namespace[job["entrypoint"]]
        if job["example_shapes"]:
            kwargs = {
                key: torch.empty(shape, dtype=dtype, device="meta")
                for key, shape in job["example_shapes"].items()
            }
            metrics = analyze_torch_callable(target, (), example_kwargs=kwargs)
        else:
            x = torch.empty((job["num_tokens"], job["hidden_size"]), dtype=dtype, device="meta")
            metrics = analyze_torch_callable(target, (x,))
        result = metrics.to_dict()
    except Exception as exc:
        result = {"error": type(exc).__name__}
    with os.fdopen(output, "w") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
