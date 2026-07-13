from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

try:
    import tenseal as ts
except ModuleNotFoundError:  # pragma: no cover - handled at runtime.
    ts = None

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_ROOT = SCRIPT_DIR.parent
REPO_ROOT = WORK_ROOT.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from he_structural_benchmark import (  # noqa: E402
    SEEDS_DEFAULT,
    split_csv,
    structural_payload_stats,
)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


def create_fedgraph_ckks_context():
    """Create the same TenSEAL CKKS context used by fedgraph-main."""
    if ts is None:
        raise RuntimeError(
            "TenSEAL is required for the CKKS benchmark. Install it with: pip install tenseal"
        )

    context = ts.context(
        scheme=ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2**40
    context.generate_galois_keys()
    context.auto_relin = True
    context.auto_rescale = True
    return context


def time_ckks_vector(
    vector_length: int,
    num_clients: int,
    repeats: int,
    seed: int,
) -> Dict[str, float]:
    context = create_fedgraph_ckks_context()
    rng = np.random.default_rng(seed)

    enc_times: List[float] = []
    agg_times: List[float] = []
    dec_times: List[float] = []
    upload_sizes: List[int] = []
    download_sizes: List[int] = []
    max_abs_errors: List[float] = []

    for repeat in range(repeats):
        plain_vectors = [
            rng.normal(loc=0.0, scale=0.01, size=vector_length).astype(np.float64)
            for _ in range(num_clients)
        ]

        encrypted_blobs: List[bytes] = []
        for values in plain_vectors:
            start = time.perf_counter()
            encrypted = ts.ckks_vector(context, values.tolist()).serialize()
            enc_times.append(time.perf_counter() - start)
            upload_sizes.append(len(encrypted))
            encrypted_blobs.append(encrypted)

        start = time.perf_counter()
        aggregate = ts.ckks_vector_from(context, encrypted_blobs[0])
        for encrypted in encrypted_blobs[1:]:
            aggregate += ts.ckks_vector_from(context, encrypted)
        aggregate_blob = aggregate.serialize()
        agg_times.append(time.perf_counter() - start)
        download_sizes.append(len(aggregate_blob))

        start = time.perf_counter()
        decrypted = np.asarray(
            ts.ckks_vector_from(context, aggregate_blob).decrypt(), dtype=np.float64
        )
        dec_times.append(time.perf_counter() - start)

        expected = np.sum(np.stack(plain_vectors, axis=0), axis=0)
        max_abs_errors.append(float(np.max(np.abs(decrypted - expected))))
        print(
            "[ckks] repeat={}/{} enc_mean={:.4f}s agg={:.4f}s dec={:.4f}s max_err={:.3e}".format(
                repeat + 1,
                repeats,
                mean(enc_times[-num_clients:]),
                agg_times[-1],
                dec_times[-1],
                max_abs_errors[-1],
            )
        )

    enc_per_vector = mean(enc_times)
    agg_per_round = mean(agg_times)
    dec_per_vector = mean(dec_times)
    upload_bytes_per_vector = mean(float(x) for x in upload_sizes)
    download_bytes_per_vector = mean(float(x) for x in download_sizes)

    return {
        "ckks_vector_length": vector_length,
        "ckks_repeats": repeats,
        "ckks_num_clients_timed": num_clients,
        "ckks_enc_seconds_per_vector": enc_per_vector,
        "ckks_agg_seconds_per_round": agg_per_round,
        "ckks_dec_seconds_per_vector": dec_per_vector,
        "ckks_enc_seconds_per_scalar": enc_per_vector / vector_length,
        "ckks_add_seconds_per_scalar": agg_per_round
        / max((num_clients - 1) * vector_length, 1),
        "ckks_dec_seconds_per_scalar": dec_per_vector / vector_length,
        "ckks_upload_bytes_per_vector": upload_bytes_per_vector,
        "ckks_download_bytes_per_vector": download_bytes_per_vector,
        "ckks_upload_bytes_per_scalar": upload_bytes_per_vector / vector_length,
        "ckks_download_bytes_per_scalar": download_bytes_per_vector / vector_length,
        "ckks_mean_max_abs_error": mean(max_abs_errors),
        "ckks_worst_max_abs_error": max(max_abs_errors) if max_abs_errors else 0.0,
        "ckks_poly_modulus_degree": 8192,
        "ckks_global_scale": float(2**40),
    }


def enrich_ckks_estimates(payload: Dict[str, float], timing: Dict[str, float]) -> Dict[str, float]:
    row = dict(payload)
    row.update(timing)

    upload_bps = timing["ckks_upload_bytes_per_scalar"]
    download_bps = timing["ckks_download_bytes_per_scalar"]
    enc_sps = timing["ckks_enc_seconds_per_scalar"]
    add_sps = timing["ckks_add_seconds_per_scalar"]
    dec_sps = timing["ckks_dec_seconds_per_scalar"]

    for mode in ("dense", "sparse"):
        enc_scalars = float(row[f"{mode}_enc_scalars"])
        dec_scalars = float(row[f"{mode}_dec_scalars"])
        add_ops = float(row[f"{mode}_add_ops"])
        row[f"{mode}_ckks_enc_seconds"] = enc_scalars * enc_sps
        row[f"{mode}_ckks_add_seconds"] = add_ops * add_sps
        row[f"{mode}_ckks_dec_seconds"] = dec_scalars * dec_sps
        row[f"{mode}_ckks_total_seconds"] = (
            row[f"{mode}_ckks_enc_seconds"]
            + row[f"{mode}_ckks_add_seconds"]
            + row[f"{mode}_ckks_dec_seconds"]
        )
        row[f"{mode}_ckks_upload_MB"] = enc_scalars * upload_bps / (1024 * 1024)
        row[f"{mode}_ckks_download_MB"] = dec_scalars * download_bps / (1024 * 1024)
        row[f"{mode}_ckks_comm_MB"] = (
            row[f"{mode}_ckks_upload_MB"] + row[f"{mode}_ckks_download_MB"]
        )

    full_scalars_per_client = float(row["num_nodes"] * row["feature_dim"])
    num_clients = float(row["num_clients"])
    row["fedgraph_full_enc_scalars"] = num_clients * full_scalars_per_client
    row["fedgraph_full_dec_scalars"] = num_clients * full_scalars_per_client
    row["fedgraph_full_add_ops"] = max(num_clients - 1, 0) * full_scalars_per_client
    row["fedgraph_full_ckks_total_seconds"] = (
        row["fedgraph_full_enc_scalars"] * enc_sps
        + row["fedgraph_full_add_ops"] * add_sps
        + row["fedgraph_full_dec_scalars"] * dec_sps
    )
    row["fedgraph_full_ckks_comm_MB"] = (
        row["fedgraph_full_enc_scalars"] * upload_bps
        + row["fedgraph_full_dec_scalars"] * download_bps
    ) / (1024 * 1024)
    return row


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: List[Dict[str, float]]) -> None:
    grouped: Dict[tuple, List[Dict[str, float]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["hops"])].append(row)

    lines = [
        "# FedGraph-style CKKS HE Benchmark Summary",
        "",
        "This benchmark uses the same TenSEAL CKKS context as fedgraph-main and estimates the one-time HE cost of FedSHA structural enhancement from measured packed-vector CKKS operations.",
        "",
        "| Dataset | Hops | Boundary ratio | Missing ratio | FedGraph full comm | FedSHA dense comm | FedSHA sparse comm | FedSHA dense time | FedSHA sparse time |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (dataset, hops), group in sorted(grouped.items()):
        lines.append(
            "| {dataset} | {hops} | {boundary:.3f} | {missing:.3f} | {full_mb:.2f} MB | {dense_mb:.2f} MB | {sparse_mb:.2f} MB | {dense_time:.2f}s | {sparse_time:.2f}s |".format(
                dataset=dataset,
                hops=int(hops),
                boundary=mean(float(r["boundary_ratio"]) for r in group),
                missing=mean(float(r["mean_missing_ratio"]) for r in group),
                full_mb=mean(float(r["fedgraph_full_ckks_comm_MB"]) for r in group),
                dense_mb=mean(float(r["dense_ckks_comm_MB"]) for r in group),
                sparse_mb=mean(float(r["sparse_ckks_comm_MB"]) for r in group),
                dense_time=mean(float(r["dense_ckks_total_seconds"]) for r in group),
                sparse_time=mean(float(r["sparse_ckks_total_seconds"]) for r in group),
            )
        )

    first = rows[0] if rows else {}
    lines.extend(
        [
            "",
            "## CKKS Timing Setup",
            "",
            f"- vector length: {int(first.get('ckks_vector_length', 0))}",
            f"- timed clients: {int(first.get('ckks_num_clients_timed', 0))}",
            f"- repeats: {int(first.get('ckks_repeats', 0))}",
            "- scheme: CKKS, poly modulus degree 8192, coeff mod bits [60, 40, 40, 60], global scale 2^40",
            "",
            "## Suggested Wording",
            "",
            "We further evaluated a privacy-compatible implementation of the one-time structural enhancement stage using TenSEAL CKKS, following the encrypted feature-aggregation protocol adopted by FedGraph. The encrypted variant only affects the initialization/enhancement stage and does not introduce repeated encrypted neighborhood communication during subsequent federated training rounds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FedGraph-style TenSEAL CKKS microbenchmark for FedSHA structural enhancement."
    )
    parser.add_argument("--datasets", default="cora,citeseer", type=str)
    parser.add_argument("--hops", default="1,2", type=str)
    parser.add_argument("--seeds", default=SEEDS_DEFAULT, type=str)
    parser.add_argument("--num_clients", default=10, type=int)
    parser.add_argument("--dirichlet_beta", default=0.1, type=float)
    parser.add_argument("--vector_length", default=8192, type=int)
    parser.add_argument("--timing_repeats", default=3, type=int)
    parser.add_argument(
        "--output_dir",
        default=str(WORK_ROOT / "results_ckks"),
        type=str,
    )
    parser.add_argument("--no_sparse_payload", action="store_true")
    args = parser.parse_args()

    first_seed = int(split_csv(args.seeds)[0])
    random.seed(first_seed)
    np.random.seed(first_seed)
    torch.manual_seed(first_seed)

    datasets = split_csv(args.datasets)
    hops_values = [int(x) for x in split_csv(args.hops)]
    seeds = [int(x) for x in split_csv(args.seeds)]
    output_dir = Path(args.output_dir)

    print(
        "[ckks] timing FedGraph-style CKKS vector_length={} clients={} repeats={}".format(
            args.vector_length,
            args.num_clients,
            args.timing_repeats,
        )
    )
    timing = time_ckks_vector(
        vector_length=args.vector_length,
        num_clients=args.num_clients,
        repeats=args.timing_repeats,
        seed=seeds[0],
    )

    rows: List[Dict[str, float]] = []
    for dataset in datasets:
        for hops in hops_values:
            for seed in seeds:
                print(f"[payload] dataset={dataset} hops={hops} seed={seed}")
                payload = structural_payload_stats(
                    dataset=dataset,
                    hops=hops,
                    num_clients=args.num_clients,
                    beta=args.dirichlet_beta,
                    seed=seed,
                    compute_sparse_payload=not args.no_sparse_payload,
                )
                rows.append(enrich_ckks_estimates(payload, timing))
                write_csv(output_dir / "ckks_he_benchmark_raw.csv", rows)

    write_markdown(output_dir / "ckks_he_benchmark_summary.md", rows)
    print(f"Wrote {output_dir / 'ckks_he_benchmark_raw.csv'}")
    print(f"Wrote {output_dir / 'ckks_he_benchmark_summary.md'}")


if __name__ == "__main__":
    main()
