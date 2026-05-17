from __future__ import annotations

import torch


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    dev = hidden_states.device
    mask = attention_mask.to(dev).bool()
    last_pos = int(attention_mask.to(dev).nonzero(as_tuple=False)[-1].item())

    parts = []
    for i in range(hidden_states.size(0)):
        layer = hidden_states[i]
        parts.append(layer[mask].mean(0))
        parts.append(layer[last_pos])

    return torch.cat(parts)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    return torch.zeros(0)


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    agg_features = aggregate(hidden_states, attention_mask)
    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)
    return agg_features
