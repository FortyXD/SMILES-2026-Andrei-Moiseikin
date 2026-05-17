"""
aggregation.py — Token aggregation strategy and feature extraction
               (student-implemented).

Converts per-token, per-layer hidden states from the extraction loop in
``solution.py`` into flat feature vectors for the probe classifier.

Two stages can be customised independently:

  1. ``aggregate`` — select layers and token positions, pool into a vector.
  2. ``extract_geometric_features`` — optional hand-crafted features
     (enabled by setting ``USE_GEOMETRIC = True`` in ``solution.py``).

Both stages are combined by ``aggregation_and_feature_extraction``, the
single entry point called from the notebook.
"""

from __future__ import annotations

import torch


def _pick_layers(n: int) -> list[int]:
    layers = [
        n // 3,
        n // 2,
        (2 * n) // 3,
        n - 4,
        n - 2,
        n - 1,
    ]
    return sorted(set(layers))


def _tail_mean(tok: torch.Tensor, size: int) -> torch.Tensor:
    return tok[:, -size:, :].mean(dim=1)


def _geo_stats(
    hidden: torch.Tensor,
    attn: torch.Tensor,
) -> torch.Tensor:
    dev = hidden.device
    mask = attn.to(device=dev, dtype=torch.bool)

    tok = hidden.float()[:, mask, :]
    layers = _pick_layers(tok.shape[0])
    picked = tok[layers]

    last = picked[:, -1, :]
    tail = picked[:, -32:, :]
    mean = tail.mean(dim=1)
    norms = tail.norm(dim=-1)

    stats: list[torch.Tensor] = [
        torch.tensor(float(tok.shape[1]), device=dev),
        torch.tensor(
            float(tok.shape[1]) / float(hidden.shape[1]),
            device=dev,
        ),
    ]
    stats.extend(last.norm(dim=-1).unbind())
    stats.extend(mean.norm(dim=-1).unbind())
    stats.extend(norms.mean(dim=1).unbind())
    stats.extend(norms.std(dim=1, unbiased=False).unbind())

    for prev, cur in zip(last[:-1], last[1:]):
        stats.append(torch.nn.functional.cosine_similarity(prev, cur, dim=0))

    for prev, cur in zip(layers[-4:-1], layers[-3:]):
        stats.append((tok[cur, -1, :] - tok[prev, -1, :]).norm())

    return torch.stack(stats).float()


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-token hidden states into a single feature vector.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
                        Layer index 0 is the token embedding; index -1 is the
                        final transformer layer.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D feature tensor of shape ``(hidden_dim,)`` or
        ``(k * hidden_dim,)`` if multiple layers are concatenated.

    Student task:
        Replace or extend the skeleton below with alternative layer selection,
        token pooling (mean, max, weighted), or multi-layer fusion strategies.
    """
    dev = hidden_states.device
    mask = attention_mask.to(device=dev, dtype=torch.bool)

    tok = hidden_states.float()[:, mask, :]

    layers = _pick_layers(tok.shape[0])
    picked = tok[layers]

    last = picked[:, -1, :]
    avg8 = _tail_mean(picked, 8)
    avg32 = _tail_mean(picked, 32)
    late = picked[-3:].mean(dim=1)

    feats = [
        last.flatten(),
        avg8.flatten(),
        avg32.flatten(),
        late.flatten(),
        (last[-3:] - avg32[-3:]).flatten(),
    ]
    return torch.cat(feats + [_geo_stats(hidden_states, attention_mask)])


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract hand-crafted geometric / statistical features from hidden states.

    Called only when ``USE_GEOMETRIC = True`` in ``solution.ipynb``.  The
    returned tensor is concatenated with the output of ``aggregate``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D float tensor of shape ``(n_geometric_features,)``.  The length
        must be the same for every sample.

    Student task:
        Replace the stub below.  Possible features: layer-wise activation
        norms, inter-layer cosine similarity (representation drift), or
        sequence length.
    """
    dev = hidden_states.device
    mask = attention_mask.to(device=dev, dtype=torch.bool)

    tok = hidden_states.float()[:, mask, :]
    last = tok[:, -1, :]
    mean = tok.mean(dim=1)

    stats: list[torch.Tensor] = []
    stats.extend(last.norm(dim=-1).unbind())
    stats.extend(mean.norm(dim=-1).unbind())
    for prev, cur in zip(last[:-1], last[1:]):
        stats.append(torch.nn.functional.cosine_similarity(prev, cur, dim=0))

    return torch.stack(stats).float()


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Aggregate hidden states and optionally append geometric features.

    Main entry point called from ``solution.ipynb`` for each sample.
    Concatenates the output of ``aggregate`` with that of
    ``extract_geometric_features`` when ``use_geometric=True``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``
                        for a single sample.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.
        use_geometric:  Whether to append geometric features.  Controlled by
                        the ``USE_GEOMETRIC`` flag in ``solution.ipynb``.

    Returns:
        A 1-D float tensor of shape ``(feature_dim,)`` where
        ``feature_dim = hidden_dim`` (or larger for multi-layer or geometric
        concatenations).
    """
    base = aggregate(hidden_states, attention_mask)  # (feature_dim,)

    if use_geometric:
        geo = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([base, geo], dim=0)

    return base
