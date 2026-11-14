"""Memory bank, nearest-neighbor patch distances and image anomaly score."""

import math

import torch
import torch.nn.functional as F


def build_memory_bank(features: torch.Tensor) -> torch.Tensor:
    """
    All reference patches as L2-normalized rows: (n_patches_total, dim).
    """
    return F.normalize(features.reshape(-1, features.shape[-1]), dim=1)


def nearest_neighbor_distances(
    queries: torch.Tensor, bank: torch.Tensor, chunk_size: int = 65536
) -> torch.Tensor:
    """Cosine distance of each query patch to its nearest bank patch (k = 1).

    Exact search, equivalent to faiss IndexFlat on normalized vectors (D003).
    The bank is processed in chunks to bound memory.
    """
    queries = F.normalize(queries, dim=1)
    best = torch.full((len(queries),), -1.0, device=queries.device)
    for start in range(0, len(bank), chunk_size):
        chunk = bank[start:start + chunk_size].to(queries.device)
        similarity = queries @ chunk.T
        best = torch.maximum(best, similarity.max(dim=1).values)
    return 1 - best


def image_score(distances: torch.Tensor) -> float:
    """Mean of the top 1% patch distances (max if there are under 100)."""
    k = math.floor(len(distances) * 0.01)
    if k == 0:
        return distances.max().item()
    return distances.topk(k).values.mean().item()
