# Dataset Availability

FedSHA is evaluated on four publicly available graph datasets: Cora, CiteSeer, Amazon-Computers, and ogbn-arxiv. These datasets are third-party reference datasets and are not redistributed in this repository.

## Dataset Sources

| Dataset | Source and loader | Data split |
|---|---|---|
| Cora | [PyTorch Geometric Planetoid](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html), `Planetoid(name="Cora")` | 140 training / 500 validation / 1,000 test nodes |
| CiteSeer | [PyTorch Geometric Planetoid](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html), `Planetoid(name="CiteSeer")` | 120 training / 500 validation / 1,000 test nodes |
| Amazon-Computers | [PyTorch Geometric Amazon](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Amazon.html), `Amazon(name="Computers")` | Random 20% / 20% / 60% train-validation-test split |
| ogbn-arxiv | [Open Graph Benchmark](https://snap-stanford.github.io/ogb-web/docs/nodeprop/#ogbn-arxiv), `PygNodePropPredDataset(name="ogbn-arxiv")` | Official OGB temporal split |

## Data Preparation

The datasets can be downloaded and preprocessed using the corresponding PyTorch Geometric and OGB dataset loaders. The dataset partitioning and experimental settings follow the descriptions provided in the FedSHA paper.

This repository provides the source code and experimental configurations required to reproduce the experiments but does not redistribute the raw dataset files.
