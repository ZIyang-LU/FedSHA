from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

import numpy as np
import torch
import torch_geometric

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_ROOT = SCRIPT_DIR.parent
REPO_ROOT = WORK_ROOT.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from fedsha import label_dirichlet_partition, load_data  # noqa: E402
from paillier import add, decrypt, encrypt, generate_keypair  # noqa: E402


SEEDS_DEFAULT = "1971,1972,1999,2025,3407"


def split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_owner(num_nodes: int, split_indices: Sequence[torch.Tensor]) -> np.ndarray:
    owner = np.full(num_nodes, -1, dtype=np.int64)
    for client_id, nodes in enumerate(split_indices):
        owner[nodes.cpu().numpy()] = client_id
    if np.any(owner < 0):
        raise ValueError("Some nodes were not assigned to any client.")
    return owner


def build_adj(edge_index: torch.Tensor, num_nodes: int) -> List[Set[int]]:
    adj = [set() for _ in range(num_nodes)]
    edges = edge_index.cpu().numpy()
    for src, dst in zip(edges[0], edges[1]):
        if src == dst:
            continue
        adj[int(src)].add(int(dst))
        adj[int(dst)].add(int(src))
    return adj


def expand_targets(nodes: torch.Tensor, edge_index: torch.Tensor, expansion_hops: int) -> Set[int]:
    targets = nodes.clone().cpu()
    for _ in range(expansion_hops):
        targets = torch_geometric.utils.k_hop_subgraph(
            targets,
            1,
            edge_index.cpu(),
            relabel_nodes=False,
        )[0].cpu()
    return set(int(x) for x in targets.tolist())


def feature_nnz_sets(features: torch.Tensor) -> List[Set[int]]:
    x = features.cpu()
    rows: List[Set[int]] = []
    for i in range(x.shape[0]):
        rows.append(set(torch.nonzero(x[i], as_tuple=False).view(-1).tolist()))
    return rows


def structural_payload_stats(
    dataset: str,
    hops: int,
    num_clients: int,
    beta: float,
    seed: int,
    compute_sparse_payload: bool,
) -> Dict[str, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    features, edge_index, _, labels, idx_train, _, _ = load_data(dataset)
    del idx_train
    num_nodes = int(labels.numel())
    feature_dim = int(features.shape[1])
    class_num = int(labels.max().item() + 1)
    split_np = label_dirichlet_partition(
        labels.cpu().numpy(),
        num_nodes,
        class_num,
        num_clients,
        beta=beta,
    )
    split_indices = [torch.tensor(np.sort(idx), dtype=torch.long) for idx in split_np]
    owner = build_owner(num_nodes, split_indices)
    adj = build_adj(edge_index, num_nodes)
    nnz_by_node = feature_nnz_sets(features) if compute_sparse_payload else None

    expansion_hops = max(hops - 1, 0)
    contribution_vectors = 0
    target_vectors = 0
    dense_add_ops = 0
    boundary_nodes = set()
    missing_ratios = []

    sparse_enc_scalars = 0
    sparse_dec_scalars = 0
    sparse_add_ops = 0

    for client_id, client_nodes in enumerate(split_indices):
        local_nodes = set(int(x) for x in client_nodes.tolist())
        for node in local_nodes:
            degree = len(adj[node])
            if degree == 0:
                continue
            remote_degree = sum(1 for nbr in adj[node] if owner[nbr] != client_id)
            if remote_degree > 0:
                boundary_nodes.add((client_id, node))
                missing_ratios.append(remote_degree / degree)

        targets = expand_targets(client_nodes, edge_index, expansion_hops)
        for target in targets:
            source_clients: Dict[int, Set[int]] = defaultdict(set)
            for nbr in adj[target]:
                src_client = int(owner[nbr])
                if src_client == client_id:
                    continue
                source_clients[src_client].add(nbr)
            if not source_clients:
                continue

            target_vectors += 1
            contribution_vectors += len(source_clients)
            dense_add_ops += max(0, len(source_clients) - 1) * feature_dim

            if nnz_by_node is not None:
                union_for_target: Set[int] = set()
                feature_source_counts: Dict[int, int] = defaultdict(int)
                for nbrs in source_clients.values():
                    union_for_source: Set[int] = set()
                    for nbr in nbrs:
                        union_for_source.update(nnz_by_node[nbr])
                    sparse_enc_scalars += len(union_for_source)
                    union_for_target.update(union_for_source)
                    for feat_idx in union_for_source:
                        feature_source_counts[feat_idx] += 1
                sparse_dec_scalars += len(union_for_target)
                sparse_add_ops += sum(max(0, count - 1) for count in feature_source_counts.values())

    dense_enc_scalars = contribution_vectors * feature_dim
    dense_dec_scalars = target_vectors * feature_dim
    dense_total_scalars = dense_enc_scalars + dense_dec_scalars

    return {
        "dataset": dataset,
        "hops": hops,
        "seed": seed,
        "num_nodes": num_nodes,
        "feature_dim": feature_dim,
        "num_clients": num_clients,
        "beta": beta,
        "boundary_node_count": len(boundary_nodes),
        "boundary_ratio": len(boundary_nodes) / max(num_nodes, 1),
        "mean_missing_ratio": float(np.mean(missing_ratios)) if missing_ratios else 0.0,
        "target_vectors": target_vectors,
        "contribution_vectors": contribution_vectors,
        "dense_enc_scalars": dense_enc_scalars,
        "dense_dec_scalars": dense_dec_scalars,
        "dense_total_scalars": dense_total_scalars,
        "dense_add_ops": dense_add_ops,
        "sparse_enc_scalars": sparse_enc_scalars,
        "sparse_dec_scalars": sparse_dec_scalars,
        "sparse_total_scalars": sparse_enc_scalars + sparse_dec_scalars,
        "sparse_add_ops": sparse_add_ops,
    }


def time_paillier(key_bits: int, sample_scalars: int, seed: int) -> Dict[str, float]:
    random.seed(seed)
    keypair = generate_keypair(bits=key_bits, seed=seed)
    pub = keypair.public
    priv = keypair.private
    values = [random.randint(-1000, 1000) for _ in range(sample_scalars)]

    start = time.perf_counter()
    ciphertexts = [encrypt(pub, value) for value in values]
    enc_seconds = time.perf_counter() - start

    start = time.perf_counter()
    acc = ciphertexts[0]
    for ct in ciphertexts[1:]:
        acc = add(pub, acc, ct)
    add_seconds = time.perf_counter() - start

    start = time.perf_counter()
    plain = [decrypt(pub, priv, ct) for ct in ciphertexts]
    dec_seconds = time.perf_counter() - start

    if plain != values:
        raise RuntimeError("Paillier round-trip check failed.")
    if decrypt(pub, priv, acc) != sum(values):
        raise RuntimeError("Paillier additive check failed.")

    return {
        "key_bits": key_bits,
        "sample_scalars": sample_scalars,
        "keygen_seconds": keypair.keygen_seconds,
        "enc_seconds_per_scalar": enc_seconds / sample_scalars,
        "add_seconds_per_op": add_seconds / max(sample_scalars - 1, 1),
        "dec_seconds_per_scalar": dec_seconds / sample_scalars,
        "ciphertext_bytes_per_scalar": pub.ciphertext_bytes,
    }


def enrich_estimates(payload: Dict[str, float], timing: Dict[str, float], plain_bytes: int) -> Dict[str, float]:
    row = dict(payload)
    row.update(timing)
    for mode in ("dense", "sparse"):
        enc_scalars = float(row[f"{mode}_enc_scalars"])
        dec_scalars = float(row[f"{mode}_dec_scalars"])
        add_ops = float(row[f"{mode}_add_ops"])
        row[f"{mode}_est_enc_seconds"] = enc_scalars * timing["enc_seconds_per_scalar"]
        row[f"{mode}_est_add_seconds"] = add_ops * timing["add_seconds_per_op"]
        row[f"{mode}_est_dec_seconds"] = dec_scalars * timing["dec_seconds_per_scalar"]
        row[f"{mode}_est_total_seconds"] = (
            row[f"{mode}_est_enc_seconds"]
            + row[f"{mode}_est_add_seconds"]
            + row[f"{mode}_est_dec_seconds"]
        )
        scalar_total = enc_scalars + dec_scalars
        row[f"{mode}_plain_bytes"] = scalar_total * plain_bytes
        row[f"{mode}_he_bytes"] = scalar_total * timing["ciphertext_bytes_per_scalar"]
        row[f"{mode}_size_blowup"] = (
            row[f"{mode}_he_bytes"] / row[f"{mode}_plain_bytes"]
            if row[f"{mode}_plain_bytes"] > 0
            else 0.0
        )
    return row


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


def write_markdown(path: Path, rows: List[Dict[str, float]]) -> None:
    grouped: Dict[tuple, List[Dict[str, float]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["hops"])].append(row)

    lines = [
        "# HE Structural Enhancement Benchmark Summary",
        "",
        "Times are estimated from sampled Paillier scalar operations.",
        "Dense payload assumes every feature dimension is encrypted.",
        "Sparse payload counts nonzero feature dimensions in aggregated contributions.",
        "",
        "| Dataset | Hops | Boundary ratio | Missing ratio | Dense HE total | Sparse HE total | Dense HE size | Sparse HE size |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (dataset, hops), group in sorted(grouped.items()):
        lines.append(
            "| {dataset} | {hops} | {boundary:.3f} | {missing:.3f} | {dense_time:.2f}s | {sparse_time:.2f}s | {dense_mb:.2f} MB | {sparse_mb:.2f} MB |".format(
                dataset=dataset,
                hops=int(hops),
                boundary=mean(float(r["boundary_ratio"]) for r in group),
                missing=mean(float(r["mean_missing_ratio"]) for r in group),
                dense_time=mean(float(r["dense_est_total_seconds"]) for r in group),
                sparse_time=mean(float(r["sparse_est_total_seconds"]) for r in group),
                dense_mb=mean(float(r["dense_he_bytes"]) for r in group) / (1024 * 1024),
                sparse_mb=mean(float(r["sparse_he_bytes"]) for r in group) / (1024 * 1024),
            )
        )
    lines.extend(
        [
            "",
            "## Suggested Wording",
            "",
            "HE is treated as an optional privacy-compatible extension for the one-time structural enhancement stage. It increases the one-time encrypted aggregation cost and ciphertext size, but it does not introduce repeated encrypted communication during subsequent federated training rounds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="HE overhead microbenchmark for FedSHA structural enhancement.")
    parser.add_argument("--datasets", default="cora,citeseer", type=str)
    parser.add_argument("--hops", default="1,2", type=str)
    parser.add_argument("--seeds", default=SEEDS_DEFAULT, type=str)
    parser.add_argument("--num_clients", default=10, type=int)
    parser.add_argument("--dirichlet_beta", default=0.1, type=float)
    parser.add_argument("--key_bits", default=1024, type=int)
    parser.add_argument("--sample_scalars", default=512, type=int)
    parser.add_argument("--plain_bytes", default=4, type=int)
    parser.add_argument("--output_dir", default=str(WORK_ROOT / "results_paillier"), type=str)
    parser.add_argument("--no_sparse_payload", action="store_true")
    args = parser.parse_args()

    datasets = split_csv(args.datasets)
    hops_values = [int(x) for x in split_csv(args.hops)]
    seeds = [int(x) for x in split_csv(args.seeds)]
    output_dir = Path(args.output_dir)

    print(f"[he] timing Paillier key_bits={args.key_bits} sample_scalars={args.sample_scalars}")
    timing = time_paillier(args.key_bits, args.sample_scalars, seed=seeds[0])
    print(
        "[he] per scalar enc={:.6f}s add={:.6f}s dec={:.6f}s cipher_bytes={}".format(
            timing["enc_seconds_per_scalar"],
            timing["add_seconds_per_op"],
            timing["dec_seconds_per_scalar"],
            int(timing["ciphertext_bytes_per_scalar"]),
        )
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
                rows.append(enrich_estimates(payload, timing, plain_bytes=args.plain_bytes))
                write_csv(output_dir / "he_benchmark_raw.csv", rows)

    write_markdown(output_dir / "he_benchmark_summary.md", rows)
    print(f"Wrote {output_dir / 'he_benchmark_raw.csv'}")
    print(f"Wrote {output_dir / 'he_benchmark_summary.md'}")


if __name__ == "__main__":
    main()
