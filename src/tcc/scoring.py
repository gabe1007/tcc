"""Memory bank, nearest-neighbor patch distances and image anomaly score."""

import math
from collections.abc import Iterable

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
    """
    Cosine distance of each query patch to its nearest bank patch (k = 1).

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


def pairwise_patch_distances(
    queries: torch.Tensor,
    references: Iterable[torch.Tensor],
    device: torch.device,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """
    Distance of each query patch to its nearest patch in each reference
    image alone: (n_queries, n_references, n_patches), on CPU.

    queries: (n_queries, n_patches, dim). Each reference: (n_views, n_patches,
    dim), its views being the rotations. The distance to a bank built from a
    subset of references is the minimum over those references, so every
    subset (and leave-one-out) is derived without a new search (D007).
    References may come from a generator, so that only one is in memory.
    """
    n_queries, n_patches, dim = queries.shape
    flat = queries.reshape(-1, dim).to(device)
    columns = []
    for reference in references:
        bank = build_memory_bank(reference).to(device)
        column = torch.cat([
            nearest_neighbor_distances(flat[start:start + chunk_size], bank)
            for start in range(0, len(flat), chunk_size)
        ])
        columns.append(column.reshape(n_queries, n_patches).cpu())
    return torch.stack(columns, dim=1)


def subset_distances(
    pairwise: torch.Tensor, subset: list[int]
) -> torch.Tensor:
    """
    Patch distances (n_queries, n_patches) to the bank of the given
    references: the minimum of their pairwise distances.
    """
    return pairwise[:, subset].min(dim=1).values


def image_score(distances: torch.Tensor) -> float:
    """
    Mean of the top 1% patch distances (max if there are under 100).
    """
    k = math.floor(len(distances) * 0.01)
    if k == 0:
        return distances.max().item()
    return distances.topk(k).values.mean().item()


def image_scores(distances: torch.Tensor) -> torch.Tensor:
    """
    Image score of each row of patch distances (n_images, n_patches): the
    batched form of image_score.
    """
    k = max(math.floor(distances.shape[1] * 0.01), 1)
    return distances.topk(k, dim=1).values.mean(dim=1)
