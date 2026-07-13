# Homomorphic Encryption Benchmark

This folder contains a compact optional benchmark for the homomorphic-encryption version of FedSHA's one-time structural enhancement stage.

It is separated from the main training code. The benchmark measures encryption/decryption and ciphertext-addition overhead; it does not rerun FedSHA training.

## Files

```text
homomorphic_encryption/
|-- scripts/
|   |-- ckks_fedgraph_style_benchmark.py
|   |-- he_structural_benchmark.py
|   |-- paillier.py
|   `-- run_ckks_he_benchmark.ps1
`-- results/
    `-- results_ckks_all4_raw.csv
```

## Run

Install TenSEAL:

```powershell
pip install tenseal
```

Run from the repository root:

```powershell
.\homomorphic_encryption\scripts\run_ckks_he_benchmark.ps1 `
  -Python "python" `
  -Datasets "cora,citeseer,computers,ogbn-arxiv" `
  -Hops "1,2" `
  -Seeds "2025" `
  -NumClients 10 `
  -Beta 0.1
```

By default, new outputs are written to:

```text
homomorphic_encryption/results/results_ckks/
```

## Scope

HE is treated as an optional privacy-compatible implementation of the structural enhancement step. It mainly affects one-time system overhead and does not modify the subsequent federated training loop.
