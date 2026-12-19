"""Adaptation strategies S1-S4 (spec v0.3 §11): model preparation only.

Each function receives the fold's trained M_Global and returns a NEW model;
the teacher passed in is never modified (fixes the original code, where
_train_epoch_hard always forwarded self.teacher_model).
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from .gnn import GlobalGAT, StudentGCN


def prepare_s1(global_model: GlobalGAT) -> GlobalGAT:
    """S1: copy; freeze both GAT layers; train only the classifier head."""
    m = copy.deepcopy(global_model)
    for p in m.encoder_parameters():
        p.requires_grad_(False)
    return m


def prepare_s2(global_model: GlobalGAT, in_dim: int = 12, seed: int = 0):
    """S2: frozen copy of the teacher plus a randomly initialised student."""
    teacher = copy.deepcopy(global_model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    return teacher, StudentGCN(in_dim)


def kd_loss(student_logits, teacher_logits, y, T: float = 3.0, alpha: float = 0.5):
    """0.5 * T^2 * KL(softmax(t/T) || softmax(s/T)) + 0.5 * CE(s, y)."""
    kl = F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1), reduction="batchmean")
    return alpha * T * T * kl + (1 - alpha) * F.cross_entropy(student_logits, y)


def prepare_s4(global_model: GlobalGAT) -> GlobalGAT:
    """S4: copy; all parameters trainable."""
    m = copy.deepcopy(global_model)
    for p in m.parameters():
        p.requires_grad_(True)
    return m


@torch.no_grad()
def node_salience(model: GlobalGAT, loader, n_nodes: int = 23) -> torch.Tensor:
    """S3 step 1: layer-2 attention received by each node (sum over incoming edges, self-loops included),
    averaged over all adaptation graphs."""
    model.eval()
    total = torch.zeros(n_nodes); count = 0
    for b in loader:
        _, (ei, alpha) = model.embed(b.x, b.edge_index, b.batch, return_attention=True)
        recv = torch.zeros(b.num_nodes).index_add_(0, ei[1], alpha.mean(-1))
        total += recv.view(-1, n_nodes).sum(0)
        count += b.num_graphs
    return total / max(count, 1)


def top_k_nodes(salience: torch.Tensor, k: int = 5) -> torch.Tensor:
    return torch.sort(torch.topk(salience, k).indices).values


def induced_subgraph(x: torch.Tensor, adj: torch.Tensor, nodes: torch.Tensor):
    """S3 step 3 for one graph: features of the kept nodes and the edges among them."""
    return x[nodes], adj[nodes][:, nodes]


def prepare_s3(global_model: GlobalGAT) -> GlobalGAT:
    """S3 step 4: copy; fine-tune all parameters on the sub-graphs ([OWNER] O-5, all params [DEFAULT])."""
    return prepare_s4(global_model)
