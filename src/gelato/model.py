"""Core Gelato model implementation.

This module contains a clean, well documented implementation of the
Gelato model together with the building blocks used by the original
paper.  The goal is to expose a small and easy to use API so that other
researchers can import the model without relying on the training
scripts contained in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import floor
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import pairwise_kernels
from torch import Tensor
from tqdm import tqdm

import util

__all__ = [
    "Gelato",
    "GelatoConfig",
    "GraphLearningConfig",
    "TopologicalHeuristicConfig",
    "PairwiseMLP",
    "Autocovariance",
]


@dataclass
class GraphLearningConfig:
    """Configuration for the learned edge-weight module."""

    type: str = "mlp"
    params: Dict[str, object] = field(default_factory=dict)


@dataclass
class TopologicalHeuristicConfig:
    """Configuration for the topological heuristic."""

    type: str = "ac"
    params: Dict[str, object] = field(default_factory=dict)


@dataclass
class GelatoConfig:
    """Configuration object holding every Gelato hyper-parameter."""

    adjacency: Tensor
    features: Tensor
    eta: float = 0.0
    alpha: float = 0.0
    beta: float = 1.0
    add_self_loops: bool = False
    trained_edge_weight_batch_size: int = 20_000
    graph_learning: GraphLearningConfig = field(default_factory=GraphLearningConfig)
    topological_heuristic: TopologicalHeuristicConfig = field(default_factory=TopologicalHeuristicConfig)
    show_progress: bool = True


class Gelato(torch.nn.Module):
    """Implementation of the Gelato link prediction model.

    The class exposes a minimal and well documented interface:

    * ``Gelato(config)`` instantiates the model directly from a
      :class:`GelatoConfig`.
    * ``forward(edges, edges_pos=None)`` takes a ``(N, 2)`` tensor of
      node pairs and returns the topological heuristic scores for each
      pair.  When ``edges_pos`` is provided and the model is in training
      mode the supplied positive edges are masked out of the adjacency
      matrix before computing the scores.  This mirrors the behaviour of
      the original implementation but is now explicit and easier to
      modify.
    """

    def __init__(
        self,
        config: Optional[GelatoConfig] = None,
        *,
        A: Optional[Tensor] = None,
        X: Optional[Tensor] = None,
        eta: float = 0.0,
        alpha: float = 0.0,
        beta: float = 1.0,
        add_self_loop: bool = False,
        trained_edge_weight_batch_size: int = 20_000,
        graph_learning_type: str = "mlp",
        graph_learning_params: Optional[Dict[str, object]] = None,
        topological_heuristic_type: str = "ac",
        topological_heuristic_params: Optional[Dict[str, object]] = None,
        show_progress: bool = True,
        device: Optional[torch.device] = None,
        **unused_kwargs: object,
    ) -> None:
        super().__init__()

        if config is None:
            if A is None or X is None:
                raise ValueError("Either a GelatoConfig or both A and X tensors must be provided.")
            graph_cfg = GraphLearningConfig(graph_learning_type, graph_learning_params or {})
            topo_cfg = TopologicalHeuristicConfig(topological_heuristic_type, topological_heuristic_params or {})
            config = GelatoConfig(
                adjacency=A,
                features=X,
                eta=eta,
                alpha=alpha,
                beta=beta,
                add_self_loops=add_self_loop,
                trained_edge_weight_batch_size=trained_edge_weight_batch_size,
                graph_learning=graph_cfg,
                topological_heuristic=topo_cfg,
                show_progress=show_progress,
            )
        else:
            if graph_learning_params is not None or topological_heuristic_params is not None:
                raise ValueError(
                    "When passing a GelatoConfig additional keyword configuration arguments are not allowed.")
            if unused_kwargs:
                raise ValueError(
                    "When passing a GelatoConfig additional keyword arguments are not allowed.")

        if unused_kwargs:
            # Keep compatibility with historical code paths that used to pass
            # extra keyword arguments (e.g. ``device``).  We simply ignore
            # them as they are not required by the modern implementation.
            pass

        self.register_buffer("A", config.adjacency.to(torch.float32), persistent=False)
        self.register_buffer("X", config.features.to(torch.float32), persistent=False)

        self.eta = float(config.eta)
        self.alpha = float(config.alpha)
        self.beta = float(config.beta)
        self.add_self_loop = bool(config.add_self_loops)
        self.trained_edge_weight_batch_size = int(config.trained_edge_weight_batch_size)
        self.show_progress = bool(config.show_progress)

        if device is not None:
            self.to(device)

        graph_learning_params = dict(config.graph_learning.params)
        topological_params = dict(config.topological_heuristic.params)

        graph_learning_factories = {
            "mlp": PairwiseMLP,
        }
        topo_factories = {
            "ac": Autocovariance,
        }

        try:
            graph_constructor = graph_learning_factories[config.graph_learning.type]
        except KeyError as exc:  # pragma: no cover - defensive programming
            raise ValueError(f"Unsupported graph learning component: {config.graph_learning.type!r}") from exc

        try:
            topo_constructor = topo_factories[config.topological_heuristic.type]
        except KeyError as exc:  # pragma: no cover - defensive programming
            raise ValueError(
                f"Unsupported topological heuristic: {config.topological_heuristic.type!r}") from exc

        self.graph_learning_type = config.graph_learning.type
        self.graph_learning_params = graph_learning_params
        self.topological_heuristic_type = config.topological_heuristic.type
        self.topological_heuristic_params = topological_params

        self.graph_learning = graph_constructor(**graph_learning_params)
        self.topological_heuristic = topo_constructor(**topological_params)

        similarity_scores = pairwise_kernels(self.X.detach().cpu().numpy(), metric="cosine")
        similarity_scores = np.asarray(similarity_scores, dtype=np.float32)
        similarity_mask = self._build_similarity_mask(similarity_scores)
        self.register_buffer("untrained_similarity_edge_mask", similarity_mask, persistent=False)
        self.register_buffer("S", self._build_similarity_tensor(similarity_scores, similarity_mask), persistent=False)

        augmented_edge_mask = self.A.to(torch.bool) | self.untrained_similarity_edge_mask
        self.register_buffer("augmented_edge_mask", augmented_edge_mask, persistent=False)
        self.augmented_edges = augmented_edge_mask.triu().nonzero(as_tuple=False)
        batches = util.compute_batches(
            self.augmented_edges,
            batch_size=self.trained_edge_weight_batch_size,
            shuffle=False,
        )
        self.augmented_edge_loader = batches if isinstance(batches, tuple) else tuple(batches)

    def _build_similarity_mask(self, similarity_scores: np.ndarray) -> Tensor:
        if self.eta == 0.0:
            return torch.zeros_like(self.A, dtype=torch.bool)

        num_edges = int((self.A != 0).sum().item())
        num_similarity_edges = max(0, floor(num_edges * self.eta))
        if num_similarity_edges == 0:
            return torch.zeros_like(self.A, dtype=torch.bool)

        similarity_scores = similarity_scores.copy()
        np.fill_diagonal(similarity_scores, 0.0)
        threshold = np.partition(similarity_scores.flatten(), -num_similarity_edges)[-num_similarity_edges]
        mask = similarity_scores > threshold
        return torch.from_numpy(mask)

    def _build_similarity_tensor(self, similarity_scores: np.ndarray, similarity_mask: Tensor) -> Tensor:
        mask = self.A.to(torch.bool) | similarity_mask.to(torch.bool)
        tensor = torch.from_numpy(np.maximum(similarity_scores, 0.0)).to(torch.float32)
        return tensor * mask

    def forward(self, edges: Tensor, edges_pos: Optional[Tensor] = None) -> Tensor:
        edges = edges.to(self.A.device)
        edges_pos = edges_pos.to(self.A.device) if edges_pos is not None else None
        adjacency = self._apply_positive_mask(edges_pos)
        trained_weights = self._compute_trained_edge_weights()
        enhanced_adjacency = self._combine_weights(adjacency, trained_weights)
        response = self.topological_heuristic(enhanced_adjacency)
        return response[tuple(edges.t())]

    def _apply_positive_mask(self, edges_pos: Optional[Tensor]) -> Tensor:
        adjacency = self.A.clone()
        if self.training and edges_pos is not None and len(edges_pos) > 0:
            adjacency[tuple(edges_pos.t())] = 0.0
        return adjacency

    def _compute_trained_edge_weights(self) -> Tensor:
        weight_matrix = torch.zeros_like(self.A)
        iterator: Iterable[Tensor] = self.augmented_edge_loader
        if self.show_progress:
            iterator = tqdm(iterator, desc="Compute trained weights", total=len(self.augmented_edge_loader))

        for batch in iterator:
            batch = batch.to(self.A.device)
            out = self.graph_learning(self.X, batch)
            weight_matrix[tuple(batch.t())] = out

        weight_matrix = weight_matrix + weight_matrix.t()
        weight_matrix.fill_diagonal_(1.0)
        return weight_matrix

    def _combine_weights(self, adjacency: Tensor, trained_weights: Tensor) -> Tensor:
        mask = self.augmented_edge_mask.to(trained_weights.device)
        similarity = self.S.to(trained_weights.device)

        combined = self.alpha * adjacency + (1 - self.alpha) * (
            mask.float() * (self.beta * trained_weights + (1 - self.beta) * similarity)
        )

        if self.add_self_loop:
            combined.fill_diagonal_(1.0)
        else:
            degrees = combined.sum(dim=1)
            isolated = degrees == 0
            combined[isolated, isolated] = 1.0
        return combined


class MLP(torch.nn.Module):
    """A simple multi-layer perceptron used as building block for Gelato."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
        relu_first: bool,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        self.lins = torch.nn.ModuleList()
        self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
        self.batch_norm = batch_norm
        self.dropout = float(dropout)
        self.relu_first = bool(relu_first)

        if self.batch_norm:
            self.bns = torch.nn.ModuleList([torch.nn.BatchNorm1d(hidden_channels)])
        else:
            self.bns = torch.nn.ModuleList()

        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
            if self.batch_norm:
                self.bns.append(torch.nn.BatchNorm1d(hidden_channels))

        self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

    def reset_parameters(self) -> None:
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            if self.relu_first:
                x = F.relu(x, inplace=True)
            if self.batch_norm:
                x = self.bns[i](x)
            if not self.relu_first:
                x = F.relu(x, inplace=True)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lins[-1](x)


class PairwiseMLP(torch.nn.Module):
    """Pairwise scoring MLP that supports permutation invariant inputs."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
        relu_first: bool,
        batch_norm: bool,
        permutation_invariant: bool,
    ) -> None:
        super().__init__()
        self.mlp = MLP(in_channels, hidden_channels, out_channels, num_layers, dropout, relu_first, batch_norm)
        self.permutation_invariant = bool(permutation_invariant)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        if self.permutation_invariant:
            edge_x = torch.cat([x[edges[:, 0]] + x[edges[:, 1]], torch.abs(x[edges[:, 0]] - x[edges[:, 1]])], dim=1)
        else:
            edge_x = torch.cat([x[edges[:, 0]], x[edges[:, 1]]], dim=1)

        logits = self.mlp(edge_x)
        probabilities = torch.softmax(logits, dim=-1)
        return probabilities[:, 1]


class Autocovariance(torch.nn.Module):
    """Topological heuristic based on graph autocovariance."""

    def __init__(self, scaling_parameter: int) -> None:
        super().__init__()
        self.scaling_parameter = int(scaling_parameter)

    def forward(self, adjacency: Tensor) -> Tensor:
        degree = adjacency.sum(dim=1)
        degree = degree.clamp_min(1e-12)
        stationary = F.normalize(degree, p=1, dim=0)
        transition = adjacency / degree.unsqueeze(1)
        autocovariance = torch.diag(stationary) @ torch.matrix_power(transition, self.scaling_parameter)
        autocovariance = autocovariance - torch.outer(stationary, stationary)
        mean = autocovariance.mean()
        std = autocovariance.std().clamp_min(1e-12)
        return (autocovariance - mean) / std
