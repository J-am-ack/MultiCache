"""Count the main DiT matrix operations from immutable, completed H3 traces.

This is algorithmic FLOP accounting, not a runtime profiler or a whole-pipeline
total. One multiply-accumulate counts as two FLOPs. No model is loaded.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

FIELDS = ("q_projection_rows", "kv_projection_rows", "output_projection_rows",
          "mlp_rows", "attention_pairs_per_head")
COMPONENTS = ("q_projection", "kv_projection", "output_projection", "ffn_gate_up",
              "ffn_down", "attention_qk_av")
METHODS = {"baseline": "none", "sencache": "sencache_stack",
           "spatial_oracle": "spatial_stack_oracle",
           "hybrid_oracle": "hybrid_stack_oracle", "hybrid_pq": "hybrid_pq"}
EXCLUDED = ["Text encoder and text token refiner", "Video/audio VAE encoding or decoding",
            "DiT input/output projections and timestep/AdaLN projections",
            "Softmax, normalization, activation, rotary embeddings, gates and residual additions",
            "Cache selection/merging, solver updates, collectives and data transfer",
            "Kernel-specific tile padding, recomputation and hardware instruction counts"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def count_block(work, arch, tp_size=1):
    """Return this TP shard's main GEMM/attention FLOPs as exact integers."""
    d, heads, hd, f = (arch[k] for k in ("hidden_size", "num_attention_heads", "attention_head_dim", "ffn_hidden_size"))
    if min(d, heads, hd, f, tp_size) < 1 or heads % tp_size or f % tp_size:
        raise ValueError("Unsupported tensor-parallel geometry")
    n = work["total_rows"]
    if type(n) is not int or n <= 0 or any(type(work[k]) is not int or work[k] < 0 for k in FIELDS):
        raise ValueError("Invalid recorded work")
    q, kv, out, mlp, pairs = (work[k] for k in FIELDS)
    if max(q, kv, out, mlp) > n or out != q or mlp != q or pairs > q*kv:
        raise ValueError("Inconsistent recorded row/attention counts")
    inner, local_f = heads // tp_size * hd, f // tp_size
    return {"q_projection": 2*q*d*inner, "kv_projection": 4*kv*d*inner,
            "output_projection": 2*out*inner*d, "ffn_gate_up": 4*mlp*d*local_f,
            "ffn_down": 2*mlp*local_f*d, "attention_qk_av": 4*pairs*inner}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compact_traces(root, arch):
    """Audit all TP ranks before compacting identical block work per step.

    Run this on the output of run_experiments.py. A compact record is emitted
    only when every block and TP rank executed identical matrix geometry.
    """
    from compare_results import audit_trace, load_run
    suite = json.loads((root / "summary_all_methods.json").read_text())
    if not suite["complete"]:
        raise ValueError("Experiment suite is incomplete")
    requests = []
    for row in suite["results"]:
        errors = []
        generation = root / row["sample_id"] / row["method"] / "generation"
        run = load_run(generation, 0, errors)
        audited = audit_trace(run, root / "traces", True, errors)
        if errors or audited["config"]["method"] != METHODS[row["method"]]:
            raise ValueError(f"Invalid experiment trace: {errors}")
        records = []
        for rank in range(4):
            directory = root / "traces" / row["job_id"] / f"rank_{rank}"
            records.append([json.loads((directory / f"step_{step:04d}.json").read_text()) for step in range(49)])
        steps = []
        for step in range(49):
            reference = records[0][step]
            first = reference["blocks"][0]
            work = {key: first[key] for key in (*FIELDS, "total_rows")}
            for rank in range(4):
                record = records[rank][step]
                if (record["decision"] != reference["decision"] or record["hidden"] != arch["hidden_size"]
                        or len(record["blocks"]) != arch["num_layers"] or record["timing_includes_validation"]):
                    raise ValueError("Different TP decisions, architecture, or diagnostic compute")
                for block in record["blocks"]:
                    if "partial_validation" in block or any(block[key] != value for key, value in work.items()):
                        raise ValueError("Blocks/ranks have different work; compact counting is unsupported")
            steps.append({"step": step, "action": reference["decision"]["action"],
                          "block_count": arch["num_layers"], "work_per_block": work})
        requests.append({"sample_id": row["sample_id"], "method": row["method"], "steps": steps})
    return {"schema_version": 1, "world_size": 4, "requests": requests}


def count_suite(work_counts, arch):
    if work_counts["schema_version"] != 1 or work_counts["world_size"] != 4:
        raise ValueError("Expected the TP4 compact work schema")
    requests = work_counts["requests"]
    samples = {r["sample_id"] for r in requests}
    if (len(samples) != 2 or len(requests) != 10 or
            {(r["sample_id"], r["method"]) for r in requests} != {(s, m) for s in samples for m in METHODS}):
        raise ValueError("Expected two prompts, each with all five methods exactly once")
    results = []
    for request in requests:
        if [step["step"] for step in request["steps"]] != list(range(49)):
            raise ValueError("Missing or duplicated denoising steps")
        total = {key: 0 for key in COMPONENTS}
        work_total = {key: 0 for key in FIELDS}
        for step in request["steps"]:
            if step["block_count"] != arch["num_layers"] or step["action"] not in {"full", "partial", "reuse"}:
                raise ValueError("Unexpected layer count or action")
            work = step["work_per_block"]
            full, local = count_block(work, arch), count_block(work, arch, 4)
            if full != {key: value * 4 for key, value in local.items()}:
                raise ValueError("TP shard sum differs from the full-model count")
            if step["action"] == "reuse" and any(full.values()):
                raise ValueError("Reuse step records matrix compute")
            for key in COMPONENTS:
                total[key] += full[key] * step["block_count"]
            for key in FIELDS:
                work_total[key] += work[key] * step["block_count"]
        flops = sum(total.values())
        results.append({"sample_id": request["sample_id"], "method": request["method"],
                        "actions": dict(Counter(step["action"] for step in request["steps"])),
                        "components_flops": total, "linear_flops": flops - total["attention_qk_av"],
                        "attention_matmul_flops": total["attention_qk_av"], "main_block_flops": flops,
                        "main_block_tflops": flops / 1e12, "per_rank_flops": [flops // 4] * 4,
                        "work_counts_one_model": work_total})
    baseline = {r["sample_id"]: r for r in results if r["method"] == "baseline"}
    for row in results:
        paired = baseline[row["sample_id"]]
        row["main_block_reduction_percent"] = 100 * (1 - row["main_block_flops"] / paired["main_block_flops"])
        if row["method"] == "spatial_oracle" and row["components_flops"] != paired["components_flops"]:
            raise ValueError("Spatial oracle unexpectedly avoided dense matrix work")
    baseline_sum = sum(r["main_block_flops"] for r in baseline.values())
    aggregates = []
    for method in METHODS:
        selected = [r for r in results if r["method"] == method]
        total = sum(r["main_block_flops"] for r in selected)
        aggregates.append({"method": method, "sample_count": len(selected), "sum_main_block_flops": total,
                           "mean_main_block_tflops": total / len(selected) / 1e12,
                           "reduction_from_paired_baselines_percent": 100 * (1 - total / baseline_sum)})
    return {"complete": True, "measurement_kind": "algorithmic_flops_from_recorded_executed_work",
            "runtime_profiler_measurement": False, "new_inference_runs": 0,
            "multiply_accumulate_flops": 2, "tflops_unit": "1e12 operations per request, not operations per second",
            "scope": "Main DiT block projections, gated FFN matrices and QK/AV attention matmuls",
            "excluded": EXCLUDED, "results": results, "by_method": aggregates}


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--work-counts", type=Path, default=None, help="Defaults to the published compact work records")
    inputs.add_argument("--traces-root", type=Path, help="A completed run_experiments.py output directory")
    parser.add_argument("--model-config", type=Path, default=base / "experiments/model_config.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arch = json.loads(args.model_config.read_text())
    work = (compact_traces(args.traces_root.resolve(), arch) if args.traces_root else
            json.loads((args.work_counts or base / "experiments/work_counts.json").read_text()))
    report = count_suite(work, arch)
    report["model_config_sha256"] = sha(args.model_config.read_bytes())
    report["architecture"] = {k: arch[k] for k in ("hidden_size", "num_layers", "num_attention_heads", "attention_head_dim", "ffn_hidden_size")}
    save(args.output, report)
    if args.traces_root:
        save(args.output.with_name(args.output.stem + "_work_counts.json"), work)
    print(json.dumps(report["by_method"], indent=2))


if __name__ == "__main__":
    main()
