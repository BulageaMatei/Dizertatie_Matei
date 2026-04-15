"""
Confident Learning — from-scratch implementation (Northcutt et al., 2021).

Implements the core pipeline without external CL libraries:

1. Per-class confidence thresholds τ_j
2. Confident joint  (count matrix): C[i,j] counts examples with noisy
   label i that the model *confidently* predicts as j
3. Calibration of C so row/column marginals match the empirical label distribution
4. Estimated joint distribution Q̂ = C_cal / sum(C_cal)
5. Label issues via per-class noise rates derived from Q̂ and pruning lowest
   self-confidence examples (and optional “confident mismatch” rule)

Reference:
    Northcutt, C., Jiang, L., & Chuang, I. (2021).
    Confident learning: Estimating uncertainty in dataset labels.
    Journal of Artificial Intelligence Research, 70, 1373-1411.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CLArtifacts:
    """Everything you typically want to report in a thesis appendix."""

    thresholds: np.ndarray
    confident_joint_raw: np.ndarray
    confident_joint_calibrated: np.ndarray
    joint_distribution: np.ndarray
    noise_rates: np.ndarray
    label_counts: np.ndarray
    issue_indices: np.ndarray


def compute_class_confidence_thresholds(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    min_examples_per_class: int = 1,
) -> np.ndarray:
    """
    For each class k ∈ {0,…,K-1}, compute τ_k as in Northcutt et al. (2021):

    Among all examples whose *argmax* prediction is k, take the m_k largest
    values of P(y=k | x), where m_k = min( #{argmax = k}, #{given label = k} ),
    bounded below by ``min_examples_per_class``. τ_k is the mean of those m_k
    confidences.

    Intuition: τ_k is a high-confidence bar for “the model really means class k”.
    """
    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n, K = pred_probs.shape
    preds = np.argmax(pred_probs, axis=1)
    label_counts = np.bincount(labels, minlength=K)

    thresholds = np.zeros(K, dtype=np.float64)
    for k in range(K):
        mask = preds == k
        count_pred = int(mask.sum())
        count_label = int(label_counts[k])
        if count_pred == 0:
            thresholds[k] = float(np.max(pred_probs[:, k]))
            continue

        m = min(count_pred, max(count_label, min_examples_per_class))
        m = max(1, min(m, count_pred))
        confidences = pred_probs[mask, k]
        top_m = np.sort(confidences)[-m:]
        thresholds[k] = float(np.mean(top_m))
    return thresholds


def build_confident_joint(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
    require_argmax: bool = True,
) -> np.ndarray:
    """
    Confident joint (count matrix) C with rows = given (noisy) label i,
    columns = predicted class j.

    C[i, j] = # { x : ỹ(x) = i  ∧  model confidently predicts j }

    “Confidently predicts j” means P(j|x) ≥ τ_j. If ``require_argmax`` (default),
    we also require argmax P(·|x) = j so each example contributes to at most one
    column (standard in Northcutt et al., 2021).
    """
    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    K = pred_probs.shape[1]
    preds = np.argmax(pred_probs, axis=1)

    C = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        mask_i = labels == i
        if not np.any(mask_i):
            continue
        for j in range(K):
            confident = pred_probs[:, j] >= thresholds[j]
            if require_argmax:
                confident &= preds == j
            C[i, j] = float(np.sum(mask_i & confident))
    return C


def calibrate_confident_joint(
    confident_joint: np.ndarray,
    label_counts: np.ndarray,
    num_iterations: int = 25,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Iteratively scale rows and columns so both marginals match ``label_counts``
    (the empirical noisy label distribution π_y). This is a nonnegative matrix
    scaling / IPF step analogous to the calibration used in Confident Learning
    before turning counts into an estimate of the latent joint.
    """
    C = np.asarray(confident_joint, dtype=np.float64).copy()
    K = C.shape[0]
    target = np.asarray(label_counts, dtype=np.float64)
    total = target.sum()
    if total <= 0:
        return C

    # If the raw matrix is nearly empty, fall back to an outer-product prior
    if C.sum() < eps:
        p = target / total
        C = np.outer(p, p) * total
        return C

    for _ in range(num_iterations):
        row_sums = C.sum(axis=1)
        for i in range(K):
            if row_sums[i] > eps:
                C[i, :] *= target[i] / row_sums[i]
            else:
                C[i, :] = target[i] / K

        col_sums = C.sum(axis=0)
        for j in range(K):
            if col_sums[j] > eps:
                C[:, j] *= target[j] / col_sums[j]
            else:
                C[:, j] = target[j] / K

    return C


def confident_joint_to_joint_distribution(C_cal: np.ndarray) -> np.ndarray:
    """Normalize calibrated counts to a probability matrix Q̂."""
    s = C_cal.sum()
    if s <= 0:
        K = C_cal.shape[0]
        return np.ones((K, K), dtype=np.float64) / (K * K)
    return C_cal / s


def estimate_noise_rates_from_joint(Q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Per noisy class i, estimated fraction of examples that are *not* truly i
    when the observed label is i (heuristic from the calibrated joint):

        ρ̂_i = 1 - Q̂[i,i] / Σ_j Q̂[i,j]

    Row i of Q̂ is proportional to “where mass goes when the tag says i”.
    Diagonal mass ≈ correctly labeled; off-diagonal ≈ mislabeled.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = Q.shape[0]
    rho = np.zeros(K, dtype=np.float64)
    for i in range(K):
        row_sum = Q[i, :].sum()
        if row_sum > eps:
            rho[i] = float(np.clip(1.0 - Q[i, i] / row_sum, 0.0, 1.0))
    return rho


def _prune_indices_by_self_confidence(
    labels: np.ndarray,
    pred_probs: np.ndarray,
    noise_rates: np.ndarray,
    label_counts: np.ndarray,
    min_examples_per_class: int,
) -> List[int]:
    """
    For each class k, remove floor(ρ̂_k * n_k) examples with label k that have
    the *lowest* self-confidence P(ỹ|x) (most suspicious under the joint estimate).
    """
    n = len(labels)
    K = pred_probs.shape[1]
    self_conf = pred_probs[np.arange(n), labels]

    issue_set: set = set()
    for k in range(K):
        n_k = int(label_counts[k])
        if n_k <= min_examples_per_class:
            continue
        idx_k = np.where(labels == k)[0]
        if len(idx_k) == 0:
            continue
        num_remove = int(np.floor(noise_rates[k] * n_k))
        num_remove = min(num_remove, n_k - min_examples_per_class)
        if num_remove <= 0:
            continue
        order = idx_k[np.argsort(self_conf[idx_k])]
        issue_set.update(order[:num_remove].tolist())
    return sorted(issue_set)


def _confident_mismatch_indices(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Examples where the given label disagrees with argmax, but the model is
    “confident” about the argmax class (P(ŷ|x) ≥ τ_ŷ). Strong indicator of
    label noise / ambiguity.
    """
    preds = np.argmax(pred_probs, axis=1)
    n = len(labels)
    mismatch = preds != labels
    confident = pred_probs[np.arange(n), preds] >= thresholds[preds]
    return np.where(mismatch & confident)[0]


def find_label_issues_scratch(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    min_examples_per_class: int = 1,
    calibration_iterations: int = 25,
    selection: str = "both",
) -> Tuple[np.ndarray, CLArtifacts]:
    """
    Full pipeline: thresholds → confident joint → calibration → Q̂ → issues.

    Parameters
    ----------
    selection
        - ``"prune"``: only lowest self-confidence per class (from ρ̂)
        - ``"mismatch"``: only confident argmax ≠ label
        - ``"both"``: union of the two sets
    """
    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    K = pred_probs.shape[1]
    label_counts = np.bincount(labels, minlength=K)

    thresholds = compute_class_confidence_thresholds(
        pred_probs, labels, min_examples_per_class=min_examples_per_class
    )
    C_raw = build_confident_joint(
        pred_probs, labels, thresholds, require_argmax=True
    )
    C_cal = calibrate_confident_joint(
        C_raw, label_counts, num_iterations=calibration_iterations
    )
    Q_hat = confident_joint_to_joint_distribution(C_cal)
    rho = estimate_noise_rates_from_joint(Q_hat)

    prune_list = _prune_indices_by_self_confidence(
        labels,
        pred_probs,
        rho,
        label_counts,
        min_examples_per_class=min_examples_per_class,
    )
    mismatch_idx = _confident_mismatch_indices(pred_probs, labels, thresholds)

    if selection == "prune":
        issue_indices = np.array(prune_list, dtype=np.int64)
    elif selection == "mismatch":
        issue_indices = np.unique(mismatch_idx)
    elif selection == "both":
        issue_indices = np.unique(np.concatenate([np.array(prune_list, dtype=np.int64), mismatch_idx]))
    else:
        raise ValueError("selection must be 'prune', 'mismatch', or 'both'")

    artifacts = CLArtifacts(
        thresholds=thresholds,
        confident_joint_raw=C_raw,
        confident_joint_calibrated=C_cal,
        joint_distribution=Q_hat,
        noise_rates=rho,
        label_counts=label_counts.astype(np.float64),
        issue_indices=issue_indices,
    )
    return issue_indices, artifacts


def artifacts_to_serializable(art: CLArtifacts) -> Dict:
    """Convert arrays to nested lists for JSON export."""

    def _round2(a: np.ndarray) -> List:
        return np.round(a, 6).tolist()

    return {
        "thresholds_per_class": _round2(art.thresholds),
        "confident_joint_raw": _round2(art.confident_joint_raw),
        "confident_joint_calibrated": _round2(art.confident_joint_calibrated),
        "joint_distribution_Q_hat": _round2(art.joint_distribution),
        "noise_rates_per_class": _round2(art.noise_rates),
        "label_counts": _round2(art.label_counts),
        "num_issues": int(len(art.issue_indices)),
        "issue_indices_sample": art.issue_indices[:200].tolist(),
    }


def save_cl_artifacts(path_prefix: str, art: CLArtifacts) -> None:
    """Save .npy matrices and a JSON summary next to ``path_prefix``."""
    np.save(path_prefix + "_thresholds.npy", art.thresholds)
    np.save(path_prefix + "_confident_joint_raw.npy", art.confident_joint_raw)
    np.save(path_prefix + "_confident_joint_calibrated.npy", art.confident_joint_calibrated)
    np.save(path_prefix + "_joint_distribution.npy", art.joint_distribution)
    np.save(path_prefix + "_noise_rates.npy", art.noise_rates)
    np.save(path_prefix + "_issue_indices.npy", art.issue_indices)
    with open(path_prefix + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(artifacts_to_serializable(art), f, indent=2)
