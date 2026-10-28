"""Object-separated supervised learning for the lightweight knowledge matcher.

Inputs are frozen features and labels traced to annotated object/part identities.
Clustering may create regions; it is never accepted as their ground truth.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .model import CategoryKnowledgeModel, ModelOutput, query_pairs
from .types import KnowledgeGraph, RegionGraph
from .solver import ownership_change_cost


@dataclass
class StructuredAssignment:
    owners: np.ndarray
    parts: np.ndarray  # -1 is null, independently of owner.


@dataclass
class TrainingSample:
    physical_object_uid: str
    regions: RegionGraph
    reference: KnowledgeGraph
    owner_labels: np.ndarray
    correspondence_sets: list[set[int] | list[int] | None]
    annotation_source: str
    # Each row: (query_i, query_k, reference_j, reference_l, compatibility 0/1).
    relation_labels: list[tuple[int, int, int, int, float]] = field(default_factory=list)
    negative_assignment: StructuredAssignment | None = None
    pose: dict[str, Any] = field(default_factory=lambda: {"status": "unknown"})
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        n, p = self.regions.region_count, len(self.reference.part_names)
        if not self.physical_object_uid or not self.annotation_source.strip():
            raise ValueError("training requires physical object identity and annotation source")
        if any(token in self.annotation_source.lower() for token in ("cluster", "predicted", "pseudo")):
            raise ValueError("clustering or model predictions cannot be training ground truth")
        self.owner_labels = np.asarray(self.owner_labels, np.int64)
        if self.owner_labels.shape != (n,) or not np.isin(self.owner_labels, [-1, 0, 1, 2]).all():
            raise ValueError("owner_labels must be aligned -1/target0/external1/unknown2")
        if len(self.correspondence_sets) != n:
            raise ValueError("correspondence_sets must align with regions")
        clean = []
        for i, value in enumerate(self.correspondence_sets):
            item = None if value is None else {int(x) for x in value}
            if item and (min(item) < 0 or max(item) >= p):
                raise ValueError("annotated correspondence index out of range")
            if item and self.owner_labels[i] in (1, 2):
                raise ValueError("external/unknown owner cannot be a target-part correspondence")
            clean.append(item)
        self.correspondence_sets = clean
        for i, k, j, l, label in self.relation_labels:
            if not (0 <= i < n and 0 <= k < n and i != k and 0 <= j < p and 0 <= l < p and label in (0, 1)):
                raise ValueError("relation supervision requires valid annotated indices and binary labels")
        if self.negative_assignment is not None:
            self._validate_assignment(self.negative_assignment)

    def _validate_assignment(self, assignment):
        n, p = self.regions.region_count, len(self.reference.part_names)
        assignment.owners = np.asarray(assignment.owners, np.int64)
        assignment.parts = np.asarray(assignment.parts, np.int64)
        if (assignment.owners.shape != (n,) or assignment.parts.shape != (n,)
                or not np.isin(assignment.owners, [0, 1, 2]).all()
                or np.any(assignment.parts < -1) or np.any(assignment.parts >= p)
                or np.any((assignment.parts >= 0) & (assignment.owners != 0))):
            raise ValueError("invalid structured assignment")


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    max_epochs: int = 100
    patience: int = 10
    weight_decay: float = 1e-4
    correspondence_weight: float = 1.0
    owner_weight: float = 1.0
    relation_weight: float = 1.0
    ranking_weight: float = 0.2
    ranking_margin: float = 0.5
    gradient_clip: float = 5.0
    seed: int = 0
    min_delta: float = 1e-5
    change_weight: float = .1

    def __post_init__(self):
        if not (0 < self.max_epochs <= 100 and self.patience >= 1 and self.learning_rate > 0
                and self.gradient_clip > 0 and self.weight_decay >= 0 and self.min_delta >= 0):
            raise ValueError("invalid training configuration (max_epochs is capped at 100)")
        weights = [self.correspondence_weight, self.owner_weight, self.relation_weight,
                   self.ranking_weight, self.ranking_margin, self.change_weight]
        if not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError("loss weights and margin must be finite/nonnegative")


@dataclass
class TrainingResult:
    history: list[dict[str, Any]]
    best_epoch: int
    best_validation_loss: float
    train_object_uids: list[str]
    validation_object_uids: list[str]
    config: dict[str, Any]
    input_summary: dict[str, Any] = field(default_factory=dict)


def set_correspondence_loss(node_logits, null_logits, allowed_sets):
    """Marginal likelihood of a valid set; repeated parts have no arbitrary order."""
    logits = torch.cat((node_logits, null_logits[:, None]), dim=1)
    losses = []
    for i, allowed in enumerate(allowed_sets):
        if allowed is None:
            continue
        index = sorted(allowed) if len(allowed) else [node_logits.shape[1]]
        losses.append(torch.logsumexp(logits[i], dim=0) - torch.logsumexp(logits[i, index], dim=0))
    return torch.stack(losses).mean() if losses else logits.sum() * 0


def _assignment_energy(model, sample, output, assignment, supervised, change_weight):
    """The same signed owner/node/relation energies as inference, normalized by nodes."""
    device = output.node_logits.device
    rows = torch.as_tensor(np.flatnonzero(supervised), device=device)
    if not len(rows):
        return output.owner_logits.sum() * 0
    owners = torch.as_tensor(assignment.owners, device=device)
    parts = torch.as_tensor(assignment.parts, device=device)
    score = output.owner_logits[rows, owners[rows]].sum()
    change = model.tensor(ownership_change_cost(sample.regions.observations, change_weight))
    score = score - change[rows, owners[rows]].sum()
    for i in rows.tolist():
        score = score + (output.null_logits[i] if parts[i] < 0 else output.node_logits[i, parts[i]])
    indices = [(i, k, int(parts[i]), int(parts[k])) for i, k in query_pairs(sample.regions)
               if supervised[i] and supervised[k] and parts[i] >= 0 and parts[k] >= 0]
    if indices:
        score = score + model.score_relations(sample.regions, sample.reference, output, indices, pose=sample.pose).sum()
    return -score / len(rows)


def _compatible_positive_parts(sample, output, owners, *, beam_width=64):
    """Find a bounded, annotation-compatible positive; never invent uniqueness.

    Only scored query edges need compatibility proof. Candidate combinations
    without a positive relation annotation are unknown, not valid positives.
    A bounded search may miss a solution; then ranking is skipped, while node
    and relation losses remain available. No all-different rule is inferred.
    """
    n = sample.regions.region_count
    candidates = {i: sorted(allowed) for i, allowed in enumerate(sample.correspondence_sets)
                  if owners[i] == 0 and allowed}
    parts = np.full(n, -1, np.int64)
    if not candidates:
        return parts
    scores = output.node_logits.detach().cpu().numpy()
    edges = {pair for pair in query_pairs(sample.regions) if pair[0] in candidates and pair[1] in candidates}
    labels = defaultdict(set)
    for i, k, j, l, value in sample.relation_labels:
        key = (i, k, j, l) if i < k else (k, i, l, j)
        labels[key].add(int(value))
    neighbours = {i: set() for i in candidates}
    for i, k in edges:
        neighbours[i].add(k)
        neighbours[k].add(i)
    proven_edges = {(i, k) for (i, k, j, l), values in labels.items()
                    if values == {1} and i in candidates and k in candidates
                    and j in candidates[i] and l in candidates[k]}
    if not edges <= proven_edges:
        return None
    degree = {i: len(neighbours[i]) for i in candidates}
    order = sorted(candidates, key=lambda i: (-degree[i], len(candidates[i]), i))
    beam = [(0., {})]
    for i in order:
        expanded = []
        for score, assignment in beam:
            for j in candidates[i]:
                compatible = True
                for k in neighbours[i] & assignment.keys():
                    l = assignment[k]
                    key = (i, k, j, l) if i < k else (k, i, l, j)
                    if labels.get(key) != {1}:
                        compatible = False
                        break
                if compatible:
                    expanded.append((score + float(scores[i, j]), {**assignment, i: j}))
        if not expanded:
            return None
        expanded.sort(key=lambda row: (-row[0], tuple(sorted(row[1].items()))))
        beam = expanded[:beam_width]
    for i, j in beam[0][1].items():
        parts[i] = j
    return parts


def _ranking_assignments(sample, output):
    """Choose a relation-compatible annotated positive and an explicitly wrong owner."""
    n = sample.regions.region_count
    supervised = sample.owner_labels >= 0
    positive = StructuredAssignment(np.where(supervised, sample.owner_labels, 2).copy(), np.full(n, -1, np.int64))
    compatible = _compatible_positive_parts(sample, output, positive.owners)
    if compatible is None:
        return positive, None, supervised
    positive.parts = compatible
    if sample.negative_assignment is not None:
        negative = sample.negative_assignment
        # A different permutation of a repeated part is not a negative.
        wrong = False
        for i in np.flatnonzero(supervised):
            valid = sample.correspondence_sets[i]
            wrong |= negative.owners[i] != positive.owners[i]
            if valid is not None:
                wrong |= (int(negative.parts[i]) not in valid) if valid else negative.parts[i] != -1
        if not wrong:
            raise ValueError("negative assignment must contradict annotated ownership or correspondence")
        return positive, negative, supervised
    if not supervised.any():
        return positive, None, supervised
    # Perturb the owner with smallest true-vs-wrong margin. It comes from an
    # annotated identity, not a clustering or pseudo-label heuristic.
    score = output.owner_logits.detach().cpu().numpy()
    candidates = []
    for i in np.flatnonzero(supervised):
        alternatives = [x for x in range(3) if x != positive.owners[i]]
        wrong = max(alternatives, key=lambda x: score[i, x])
        candidates.append((score[i, positive.owners[i]] - score[i, wrong], int(i), wrong))
    _, i, wrong = min(candidates)
    negative = StructuredAssignment(positive.owners.copy(), positive.parts.copy())
    negative.owners[i] = wrong
    negative.parts[i] = -1
    if wrong == 0 and output.node_logits.shape[1]:
        best = int(output.node_logits[i].detach().argmax())
        if output.node_logits[i, best] > output.null_logits[i]:
            negative.parts[i] = best
    return positive, negative, supervised


def sample_loss(model: CategoryKnowledgeModel, sample: TrainingSample, config: TrainingConfig):
    if sample.metadata.get("supervision") == "owner_only":
        # Real known-pixel calibration contains no part correspondence labels.
        # Avoid constructing pixel×prototype node tensors or training those heads.
        if any(x is not None for x in sample.correspondence_sets) or sample.relation_labels:
            raise ValueError("owner-only calibration cannot carry part supervision")
        logits = model.score_owners(sample.regions)
        labels = model.tensor(sample.owner_labels, dtype=torch.long)
        keep = labels >= 0
        owner = F.cross_entropy(logits[keep], labels[keep]) if keep.any() else logits.sum() * 0
        zero = logits.sum() * 0
        ranking = zero
        if keep.any():
            energies = -logits + model.tensor(ownership_change_cost(sample.regions.observations, config.change_weight))
            selected = energies[keep]
            truth = labels[keep]
            correct = selected.gather(1, truth[:, None]).squeeze(1)
            wrong = selected.masked_fill(F.one_hot(truth, 3).bool(), torch.inf).min(1).values
            ranking = F.relu(config.ranking_margin + correct - wrong).mean()
        total = config.owner_weight * owner + config.ranking_weight * ranking
        return total, {"loss": float(total.detach()), "correspondence": 0., "owner": float(owner.detach()),
                       "relation": 0., "ranking": float(ranking.detach()), "ranking_eligible": bool(keep.any())}
    output = model(sample.regions, sample.reference, pose=sample.pose)
    correspondence = set_correspondence_loss(output.node_logits, output.null_logits, sample.correspondence_sets)
    labels = model.tensor(sample.owner_labels, dtype=torch.long)
    keep = labels >= 0
    owner = F.cross_entropy(output.owner_logits[keep], labels[keep]) if keep.any() else output.owner_logits.sum() * 0
    if sample.relation_labels:
        indices = [row[:4] for row in sample.relation_labels]
        targets = model.tensor([row[4] for row in sample.relation_labels])
        relation = F.binary_cross_entropy_with_logits(
            model.score_relations(sample.regions, sample.reference, output, indices, pose=sample.pose), targets)
    else:
        relation = output.node_logits.sum() * 0
    positive, negative, supervised = _ranking_assignments(sample, output)
    ranking = output.node_logits.sum() * 0
    if negative is not None:
        ranking = F.relu(config.ranking_margin + _assignment_energy(model, sample, output, positive, supervised, config.change_weight)
                         - _assignment_energy(model, sample, output, negative, supervised, config.change_weight))
    total = (config.correspondence_weight * correspondence + config.owner_weight * owner
             + config.relation_weight * relation + config.ranking_weight * ranking)
    metrics = {"loss": float(total.detach()), "correspondence": float(correspondence.detach()),
               "owner": float(owner.detach()), "relation": float(relation.detach()), "ranking": float(ranking.detach()),
               "ranking_eligible": negative is not None}
    return total, metrics


def _groups(samples):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.physical_object_uid].append(sample)
    return groups


def _evaluate(model, groups, config):
    model.eval()
    per_object = []
    with torch.no_grad():
        for samples in groups.values():
            per_object.append(np.mean([sample_loss(model, sample, config)[1]["loss"] for sample in samples]))
    return float(np.mean(per_object))


def _input_summary(groups):
    samples = [sample for values in groups.values() for sample in values]
    named = [int(np.count_nonzero(np.linalg.norm(sample.regions.text_features, axis=1)))
             for sample in samples]
    return {"samples": len(samples), "text_named_regions": sum(named),
            "samples_with_text": sum(value > 0 for value in named),
            "text_input_sources": sorted({sample.regions.metadata.get("text_input_source", "provided_input")
                                          for sample, count in zip(samples, named) if count}),
            "same_object_exact_samples": sum(sample.metadata.get("reference_mode") == "same_object_exact" for sample in samples),
            "cross_object_semantic_samples": sum(sample.metadata.get("reference_mode") == "cross_object_semantic" for sample in samples),
            "simulated_text_is_scene_observation": False}


def fit_model(model: CategoryKnowledgeModel, train_samples, validation_samples,
              config: TrainingConfig | None = None) -> TrainingResult:
    """AdamW, one equally weighted update per physical object, validation early stop."""
    config = config or TrainingConfig()
    train, validation = _groups(list(train_samples)), _groups(list(validation_samples))
    if not train or not validation:
        raise ValueError("both training and independent validation objects are required")
    overlap = set(train) & set(validation)
    if overlap:
        raise ValueError(f"physical object leakage between train and validation: {sorted(overlap)}")
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_loss, best_epoch, stale, history, best_state = float("inf"), 0, 0, [], None
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        object_uids = list(train)
        rng.shuffle(object_uids)
        train_losses = []
        ranking_used = ranking_skipped = 0
        for uid in object_uids:
            optimizer.zero_grad(set_to_none=True)
            object_losses = []
            for sample in train[uid]:
                loss, metrics = sample_loss(model, sample, config)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite training loss for object {uid}")
                (loss / len(train[uid])).backward()
                object_losses.append(metrics["loss"])
                ranking_used += int(metrics["ranking_eligible"])
                ranking_skipped += int(not metrics["ranking_eligible"])
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            train_losses.append(float(np.mean(object_losses)))
        validation_loss = _evaluate(model, validation, config)
        if not np.isfinite(validation_loss):
            raise ValueError("nonfinite validation loss")
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "validation_loss": validation_loss,
                        "ranking_used_samples": ranking_used, "ranking_skipped_samples": ranking_skipped})
        if validation_loss < best_loss - config.min_delta:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(history, best_epoch, best_loss, sorted(train), sorted(validation), asdict(config),
                          {"train": _input_summary(train), "validation": _input_summary(validation)})


def _empty_stream_summary():
    return {"samples": 0, "text_named_regions": 0, "samples_with_text": 0, "text_input_sources": [],
            "same_object_exact_samples": 0, "cross_object_semantic_samples": 0,
            "simulated_text_is_scene_observation": False}


def _add_stream_summary(summary, sample):
    named = int(np.count_nonzero(np.linalg.norm(sample.regions.text_features, axis=1)))
    summary["samples"] += 1
    summary["text_named_regions"] += named
    summary["samples_with_text"] += int(named > 0)
    if named:
        source = sample.regions.metadata.get("text_input_source", "provided_input")
        summary["text_input_sources"] = sorted(set(summary["text_input_sources"]) | {source})
    for mode in ("same_object_exact", "cross_object_semantic"):
        summary[mode + "_samples"] += int(sample.metadata.get("reference_mode") == mode)


def fit_model_streaming(model: CategoryKnowledgeModel, train_source, validation_source,
                        config: TrainingConfig | None = None, *, resume_state=None,
                        checkpoint_callback=None, progress_callback=None, progress_every=100) -> TrainingResult:
    """Object-balanced AdamW without retaining augmented samples in memory.

    Sources expose object_uids, sample_count(uid), iter_object_samples(uid, epoch).
    Validation sources must hold their augmentations fixed. Checkpoints contain
    epoch-boundary optimizer/current/best states and restore the exact shuffle.
    """
    config = config or TrainingConfig()
    train_uids, validation_uids = sorted(train_source.object_uids), sorted(validation_source.object_uids)
    if not train_uids or not validation_uids or progress_every < 1:
        raise ValueError("training and independent validation objects and positive progress interval required")
    if set(train_uids) & set(validation_uids):
        raise ValueError("physical object leakage between train and validation")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    best_loss, best_epoch, stale, history, best_state, completed_epoch = float("inf"), 0, 0, [], None, 0
    summary = {"train": _empty_stream_summary(), "validation": _empty_stream_summary()}
    if resume_state is not None:
        if resume_state.get("format") != "category_knowledge_stream_v1":
            raise ValueError("unsupported streaming resume state")
        if resume_state["train_object_uids"] != train_uids or resume_state["validation_object_uids"] != validation_uids:
            raise ValueError("resume physical-object split differs from current source")
        model.load_state_dict(resume_state["state_dict"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        completed_epoch = int(resume_state["completed_epoch"])
        best_loss, best_epoch, stale = resume_state["best_validation_loss"], resume_state["best_epoch"], resume_state["stale_epochs"]
        best_state, history = deepcopy(resume_state["best_state_dict"]), deepcopy(resume_state["history"])
        summary = deepcopy(resume_state["input_summary"])
        torch.set_rng_state(resume_state["torch_rng_state"])
        for _ in range(completed_epoch):
            previous_order = train_uids.copy()
            rng.shuffle(previous_order)
    started, last_progress = time.monotonic(), time.monotonic()
    for epoch in range(completed_epoch + 1, config.max_epochs + 1):
        if stale >= config.patience:
            break
        model.train()
        object_uids = train_uids.copy()
        rng.shuffle(object_uids)
        losses = []
        ranking_used = ranking_skipped = 0
        summary = {"train": _empty_stream_summary(), "validation": _empty_stream_summary()}
        for number, uid in enumerate(object_uids, 1):
            optimizer.zero_grad(set_to_none=True)
            expected = train_source.sample_count(uid)
            if expected < 1:
                raise ValueError(f"{uid}: physical object has no training samples")
            object_losses = []
            for sample in train_source.iter_object_samples(uid, epoch):
                if sample.physical_object_uid != uid:
                    raise ValueError("source yielded a different physical object")
                loss, metrics = sample_loss(model, sample, config)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite training loss for object {uid}")
                (loss / expected).backward()
                object_losses.append(metrics["loss"])
                ranking_used += int(metrics["ranking_eligible"])
                ranking_skipped += int(not metrics["ranking_eligible"])
                _add_stream_summary(summary["train"], sample)
                del sample, loss
            if len(object_losses) != expected:
                raise ValueError(f"{uid}: source sample_count does not match yielded samples")
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            losses.append(float(np.mean(object_losses)))
            now = time.monotonic()
            if progress_callback and (number % progress_every == 0 or number == len(object_uids) or now - last_progress >= 60):
                progress_callback({"phase": "train", "epoch": epoch, "objects_done": number,
                                   "objects_total": len(object_uids), "train_loss_so_far": float(np.mean(losses)),
                                   "samples_done": summary["train"]["samples"], "elapsed_seconds": now - started})
                last_progress = now
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for number, uid in enumerate(validation_uids, 1):
                object_losses = []
                for sample in validation_source.iter_object_samples(uid, 0):
                    if sample.physical_object_uid != uid:
                        raise ValueError("validation source yielded a different physical object")
                    object_losses.append(sample_loss(model, sample, config)[1]["loss"])
                    _add_stream_summary(summary["validation"], sample)
                    del sample
                if len(object_losses) != validation_source.sample_count(uid) or not object_losses:
                    raise ValueError(f"{uid}: incomplete validation samples")
                validation_losses.append(float(np.mean(object_losses)))
                now = time.monotonic()
                if progress_callback and (number % progress_every == 0 or number == len(validation_uids) or now - last_progress >= 60):
                    progress_callback({"phase": "validation", "epoch": epoch, "objects_done": number,
                                       "objects_total": len(validation_uids), "elapsed_seconds": now - started})
                    last_progress = now
        validation_loss = float(np.mean(validation_losses))
        if not np.isfinite(validation_loss):
            raise ValueError("nonfinite validation loss")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": validation_loss,
                        "ranking_used_samples": ranking_used, "ranking_skipped_samples": ranking_skipped})
        if validation_loss < best_loss - config.min_delta:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
        if checkpoint_callback:
            checkpoint_callback({"format": "category_knowledge_stream_v1", "completed_epoch": epoch,
                                 "state_dict": deepcopy(model.state_dict()), "optimizer_state_dict": optimizer.state_dict(),
                                 "best_state_dict": best_state, "best_validation_loss": best_loss,
                                 "best_epoch": best_epoch, "stale_epochs": stale, "history": history,
                                 "train_object_uids": train_uids, "validation_object_uids": validation_uids,
                                 "input_summary": summary, "config": asdict(config),
                                 "torch_rng_state": torch.get_rng_state()})
    if best_state is None:
        raise ValueError("no completed training epoch or resumable best state")
    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(history, best_epoch, best_loss, train_uids, validation_uids, asdict(config), summary)


def save_checkpoint(model: CategoryKnowledgeModel, path, *, result: TrainingResult | None = None,
                    metadata: dict[str, Any] | None = None):
    """Portable CPU weights plus architecture and object split; no frozen-model assets."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "category_knowledge_v1", "model_config": {"text_dim": model.text_dim,
               "relation_hierarchy": model.relation_hierarchy},
               "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
               "training": asdict(result) if result is not None else None, "metadata": metadata or {}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, *, device="cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("format") != "category_knowledge_v1":
        raise ValueError("unsupported category knowledge checkpoint format")
    configuration = dict(payload["model_config"])
    configuration.setdefault("relation_hierarchy", False)  # Earlier checkpoints used only leaf relations.
    model = CategoryKnowledgeModel(**configuration).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, {"training": payload.get("training"), "metadata": payload.get("metadata", {})}
