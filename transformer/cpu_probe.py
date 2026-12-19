"""Offline, batch-one NumPy forward timings for Span and the order-802 mixed student."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__":
    for variable in THREAD_VARS:
        os.environ[variable] = "1"

import numpy as np

from inference import BOS, HERE, KV, verified
from student import Student

PREFIXES = (16, 224)
STEPS = 32
REPLAYS = 4
ATOL = 5e-5
TEXT = b"The bird turned back at the river. It landed on a stone and watched the water rush past. "


def describe(model):
    arrays = [model.words, model.pos, model.gain]
    for block in model.blocks:
        arrays.extend(block)
    if any(a.dtype != np.float32 for a in arrays):
        raise ValueError("expected float32 weights")
    # Two arrays per block, each with all heads' channels.
    stride = 2 * len(model.blocks) * model.words.shape[1] * 4
    if KV(model, model.context).buffer.nbytes != stride * model.context:
        raise ValueError("unexpected cache layout")
    return dict(weights_sha256=model.weights_sha256, blocks=len(model.blocks),
                parameters=sum(a.size for a in arrays), weight_bytes=sum(a.nbytes for a in arrays),
                kv_bytes_per_position=stride, kv_bytes_at_capacity=stride * model.context)


def check(model, ids, cut, stride):
    """Check every vocabulary logit at the prompt end and after each additional ID."""
    reference = model.forward(ids)[cut - 1:]
    outputs = {}
    for kind, cache in (("dynamic", []), ("fixed", KV(model, len(ids)))):
        rows = [model.forward(ids[:cut], cache, last=True)]
        for token in ids[cut:]:
            rows.append(model.forward([token], cache, last=True))
        outputs[kind] = np.concatenate(rows)
        if kind == "fixed":
            size = cache.buffer.nbytes
            if cache.size != len(ids):
                raise ValueError("wrong number of cached positions")
        else:
            size = sum(a.nbytes for pair in cache for a in pair)
        if size != len(ids) * stride:
            raise ValueError("wrong cache payload size")

    def gap(a, b):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("invalid logits")
        error = float(np.max(np.abs(a - b)))
        if error > ATOL:
            raise ValueError(f"max logit error {error} exceeds {ATOL}")
        return error

    return dict(dynamic_vs_full=gap(outputs["dynamic"], reference),
                fixed_vs_full=gap(outputs["fixed"], reference),
                fixed_vs_dynamic=gap(outputs["fixed"], outputs["dynamic"]))


def measure(model, prefix, tail, kind):
    prefill = decode = 0
    extent = len(prefix) + len(tail)
    for _ in range(REPLAYS):
        start = perf_counter_ns()
        cache = KV(model, extent) if kind == "fixed" else []
        model.forward(prefix, cache, last=True)
        middle = perf_counter_ns()
        for token in tail:
            model.forward([token], cache, last=True)
        end = perf_counter_ns()
        del cache
        prefill += middle - start
        decode += end - middle
    return prefill, decode


def run():
    models = {"span": verified(HERE / "checkpoints/span"), "mixed_802": Student("mixed")}
    span = models["span"]
    details = {name: describe(m) for name, m in models.items()}
    if [d["parameters"] for d in details.values()] != [853120, 524928]:
        raise ValueError("unexpected model sizes")
    if any(m.merges_sha256 != span.merges_sha256 or m.context != 256 for m in models.values()):
        raise ValueError("expected shared tokenizer and 256 positions")
    stream = [BOS] + span.codec.encode(TEXT * 10)[:255]
    if len(stream) != 256:
        raise ValueError("short fixture")
    tail = stream[-STEPS:]
    cases, timings, inputs = [], [], []
    for cut in PREFIXES:
        prefix = stream[:cut]
        ids = prefix + tail
        digest = sha256(np.asarray(ids, "<u2").tobytes()).hexdigest()
        record = dict(prefix_positions=cut, ids_sha256_u16le=digest, max_abs_logit_error={})
        inputs.append(record)
        for name, model in models.items():
            stride = details[name]["kv_bytes_per_position"]
            record["max_abs_logit_error"][name] = check(model, ids, cut, stride)
            for kind in ("dynamic", "fixed"):
                cases.append((model, prefix, tail, kind))
                copied = stride * sum(range(cut, len(ids))) if kind == "dynamic" else 0
                timings.append(dict(model=name, prefix_positions=cut, cache=kind,
                                    final_kv_bytes=stride * len(ids), old_kv_bytes_recopied=copied,
                                    prefill_ns=[], decode_ns=[]))

    # Finite warm-up. Rotate both directions so each case occupies each slot twice.
    for case in cases:
        measure(*case)
    count = len(cases)
    for start in range(count):
        for direction in (1, -1):
            for slot in range(count):
                i = (start + direction * slot) % count
                prefill, decode = measure(*cases[i])
                timings[i]["prefill_ns"].append(prefill)
                timings[i]["decode_ns"].append(decode)
    for row in timings:
        row["median_prefill_ms"] = median(row["prefill_ns"]) / REPLAYS / 1e6
        row["median_decode_us_per_token"] = median(row["decode_ns"]) / REPLAYS / STEPS / 1e3
        row["decode_tokens_per_second"] = 1e6 / row["median_decode_us_per_token"]

    try:
        config = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas") or {}
    except TypeError:  # Older NumPy versions have no dicts mode.
        config = {}
    return dict(host=dict(system=platform.platform(), processor=platform.processor(),
                          logical_cpus=os.cpu_count(), python=platform.python_version(),
                          numpy=np.__version__, blas=config.get("name"), blas_version=config.get("version"),
                          thread_env={k: os.environ.get(k) for k in THREAD_VARS}),
                models=details, merges_sha256=span.merges_sha256, inputs=inputs, atol=ATOL,
                decode_steps=STEPS, replays_per_round=REPLAYS, warmup_rounds=1, rounds=2 * count,
                timing_unit="ns summed over all replays in a round", timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON to this path instead of stdout")
    args = parser.parse_args()
    report = json.dumps(run(), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
