"""Resume / best-checkpoint-selection tests for the RQ-VAE trainer.

These tests drive the real ``train()`` entry point with an in-memory dataset
and a stubbed health computation, so selection-chain behavior is exercised
exactly as production runs it (checkpoint writes, strict-better gating,
results.json emission) without any data download.
"""
import json
import os

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from genrec.models.rqvae import QuantizeForwardMode, RqVae
from genrec.trainers import rqvae_trainer as rt


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------

class NumpyItemDataset(Dataset):
    """Mimics P5AmazonReviewsItemDataset: __getitem__ returns an array row."""

    def __init__(self, root=None, train_test_split="train",
                 encoder_model_name=None):
        g = torch.Generator().manual_seed(2024)
        self.data = torch.randn(48, 6, generator=g).numpy()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


@pytest.fixture
def single_process_loaders(monkeypatch):
    """The trainer hardcodes 16 persistent workers, which Windows spawn
    cannot relaunch from a pytest session; force in-process loading."""
    real_init = DataLoader.__init__

    def _init(self, *args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs.pop("prefetch_factor", None)
        kwargs.pop("persistent_workers", None)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(rt.DataLoader, "__init__", _init)


def _health(collision, min_usage, codebook_size=4, n_layers=2, total=48):
    """Build a health dict shaped like summarize_semantic_ids output."""
    unique = max(1, round(total * (1.0 - collision)))
    return {
        "collision_rate": float(collision),
        "total_items": total,
        "unique_semantic_ids": unique,
        "layer_usage": [float(min_usage)] * n_layers,
        "layer_max_frequency": [1.0 / codebook_size] * n_layers,
        "min_codebook_usage": float(min_usage),
    }


def _scripted_health(monkeypatch, sequence):
    """Replace compute_codebook_health with a deterministic call sequence.

    The returned list is shared (mutate it / append between trainer runs) so a
    two-run test can describe the exact evaluations of each run without the
    counter resetting.
    """
    calls = {"n": 0}
    values = list(sequence)

    def _fake(model, dataloader, device, codebook_size, accelerator=None):
        idx = min(calls["n"], len(values) - 1)
        value = values[idx]
        calls["n"] += 1
        return dict(value)

    monkeypatch.setattr(rt, "compute_codebook_health", _fake)
    return calls, values


def _base_train_kwargs(save_dir, **overrides):
    kwargs = dict(
        batch_size=16,
        vae_input_dim=6,
        vae_n_cat_feats=0,
        vae_embed_dim=4,
        vae_hidden_dims=[8],
        vae_codebook_size=4,
        vae_n_layers=2,
        use_kmeans_init=False,
        vae_codebook_mode=QuantizeForwardMode.STE,
        vae_codebook_last_layer_mode=QuantizeForwardMode.STE,
        dataset=NumpyItemDataset,
        save_dir_root=save_dir,
        do_eval=True,
        wandb_logging=False,
        save_model_every=1000,
        min_codebook_usage=0.8,
        seed=42,
    )
    kwargs.update(overrides)
    return kwargs


def _load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Pure unit tests for the resume-state helper
# ---------------------------------------------------------------------------

def test_restore_selection_state_returns_none_on_legacy_bare_checkpoint():
    key, health, metrics = rt.restore_selection_state(
        {"model": {}, "optimizer": {}}, min_codebook_usage=0.8,
    )
    assert key is None
    assert health is None
    assert metrics is None


def test_restore_selection_state_recomputes_key_from_legacy_health():
    # Old "best" checkpoints carried codebook_health but no best_health_key.
    snapshot = _health(collision=0.1, min_usage=0.9)
    key, health, metrics = rt.restore_selection_state(
        {"codebook_health": snapshot}, min_codebook_usage=0.8,
    )
    assert key == rt.health_selection_key(snapshot, 0.8)
    assert health == snapshot
    assert metrics["min_codebook_usage"] == pytest.approx(0.9)
    assert metrics["collision_rate"] == pytest.approx(0.1)


def test_restore_selection_state_prefers_explicit_key_and_new_snapshot_field():
    snapshot = _health(collision=0.2, min_usage=0.85)
    stored_key = (1, -0.2, 0.85)
    key, health, metrics = rt.restore_selection_state(
        {
            "best_health_key": stored_key,
            "best_codebook_health": snapshot,
            "best_metrics": {"collision_rate": 0.2, "min_codebook_usage": 0.85},
        },
        min_codebook_usage=0.8,
    )
    assert key == stored_key
    assert health is snapshot
    assert metrics["collision_rate"] == pytest.approx(0.2)


def test_metrics_from_health_snapshot_only_contains_health_block():
    metrics = rt.metrics_from_health_snapshot(
        _health(collision=0.3, min_usage=1.0)
    )
    assert set(metrics) == {
        "collision_rate", "unique_semantic_ids", "total_items",
        "layer_usage", "layer_max_frequency", "min_codebook_usage",
    }
    assert metrics["layer_usage"] == [1.0, 1.0]


def test_strict_better_gate_rejects_equal_key():
    # Guard the comparison itself: equal keys must never authorize a rewrite.
    good = _health(collision=0.1, min_usage=0.9)
    key = rt.health_selection_key(good, 0.8)
    assert not (key > key)


# ---------------------------------------------------------------------------
# Iteration-mode integration tests
# ---------------------------------------------------------------------------

def test_iter_resume_keeps_best_checkpoint_and_results_describe_it(
    tmp_path, monkeypatch, single_process_loaders,
):
    good = _health(collision=0.10, min_usage=1.0)
    bad = _health(collision=0.50, min_usage=0.25)
    calls, values = _scripted_health(monkeypatch, [good, bad, bad])

    save_dir = str(tmp_path / "run")
    # First run: 4 iters, evaluations at 2 and 4 -> good health wins.
    rt.train(**_base_train_kwargs(
        save_dir, iterations=4, eval_every=2,
    ))
    assert calls["n"] == 2

    best_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    assert os.path.isfile(best_path)
    before = torch.load(best_path, map_location="cpu", weights_only=False)
    assert before["best_health_key"] == rt.health_selection_key(good, 0.8)
    first_weights = {k: v.clone() for k, v in before["model"].items()}
    first_snapshot = before[rt._BEST_HEALTH_FIELD]
    assert first_snapshot["collision_rate"] == pytest.approx(0.10)

    # Resume from the best checkpoint for 4 more iters with worse health.
    # Run-2 evaluations land at global iters 6 and 8 -> values[2:].
    rt.train(**_base_train_kwargs(
        save_dir, iterations=8, eval_every=2,
        pretrained_rqvae_path=best_path,
    ))

    after = torch.load(best_path, map_location="cpu", weights_only=False)
    # The strictly-worse candidate must not have overwritten the best file.
    assert after["best_health_key"] == before["best_health_key"]
    for name, tensor in first_weights.items():
        assert torch.equal(after["model"][name], tensor), name
    assert after[rt._BEST_HEALTH_FIELD]["collision_rate"] == pytest.approx(0.10)

    payload = _load_json(os.path.join(save_dir, "results.json"))
    # results.json health block matches the surviving best checkpoint,
    # not the worse health observed at the final evaluation.
    assert payload["metrics"]["collision_rate"] == pytest.approx(0.10)
    assert payload["metrics"]["min_codebook_usage"] == pytest.approx(1.0)
    assert payload["metrics"]["unique_semantic_ids"] == \
        first_snapshot["unique_semantic_ids"]


def test_iter_resume_writes_new_best_only_when_strictly_better(
    tmp_path, monkeypatch, single_process_loaders,
):
    good = _health(collision=0.30, min_usage=1.0)
    better = _health(collision=0.10, min_usage=1.0)
    calls, values = _scripted_health(monkeypatch, [good])
    values.append(better)  # the single evaluation of the resumed run

    save_dir = str(tmp_path / "run")
    rt.train(**_base_train_kwargs(
        save_dir, iterations=2, eval_every=2,
    ))
    best_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    before = torch.load(best_path, map_location="cpu", weights_only=False)
    assert before["best_health_key"] == rt.health_selection_key(good, 0.8)

    rt.train(**_base_train_kwargs(
        save_dir, iterations=4, eval_every=2,
        pretrained_rqvae_path=best_path,
    ))
    after = torch.load(best_path, map_location="cpu", weights_only=False)
    # Strictly better candidate (lower collision, same healthy tier) wins.
    assert after["best_health_key"] == rt.health_selection_key(better, 0.8)
    assert after["best_health_key"] > before["best_health_key"]
    assert after[rt._BEST_HEALTH_FIELD]["collision_rate"] == pytest.approx(0.10)

    payload = _load_json(os.path.join(save_dir, "results.json"))
    assert payload["metrics"]["collision_rate"] == pytest.approx(0.10)


def test_iter_resume_from_legacy_bare_checkpoint_degrades_safely(
    tmp_path, monkeypatch, single_process_loaders,
):
    # Hand-craft a legacy checkpoint containing only model weights: no
    # optimizer/scheduler/best fields, no epoch/iter progress.
    model = RqVae(
        input_dim=6, embed_dim=4, hidden_dims=[8], codebook_size=4,
        codebook_kmeans_init=False, n_layers=2, n_cat_features=0,
        codebook_mode=QuantizeForwardMode.STE,
        codebook_last_layer_mode=QuantizeForwardMode.STE,
    )
    save_dir = str(tmp_path / "run")
    os.makedirs(save_dir, exist_ok=True)
    legacy_path = os.path.join(save_dir, "legacy.pt")
    torch.save(
        {"model": model.state_dict(), "model_config": model.config},
        legacy_path,
    )

    _scripted_health(monkeypatch, [_health(collision=0.2, min_usage=1.0)])
    # Must not raise on missing optimizer/scheduler/progress/health fields.
    rt.train(**_base_train_kwargs(
        save_dir, iterations=2, eval_every=2,
        pretrained_rqvae_path=legacy_path,
    ))
    assert os.path.isfile(os.path.join(save_dir, "checkpoint_best_health.pt"))
    payload = _load_json(os.path.join(save_dir, "results.json"))
    assert payload["metrics"]["min_codebook_usage"] == pytest.approx(1.0)


def test_iter_resume_from_legacy_health_checkpoint_recovers_selection(
    tmp_path, monkeypatch, single_process_loaders,
):
    # Legacy best format: codebook_health present, best_health_key absent.
    old_snapshot = _health(collision=0.15, min_usage=0.9)
    model = RqVae(
        input_dim=6, embed_dim=4, hidden_dims=[8], codebook_size=4,
        codebook_kmeans_init=False, n_layers=2, n_cat_features=0,
        codebook_mode=QuantizeForwardMode.STE,
        codebook_last_layer_mode=QuantizeForwardMode.STE,
    )
    save_dir = str(tmp_path / "run")
    os.makedirs(save_dir, exist_ok=True)
    legacy_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    torch.save(
        {
            "iter": 3,
            "model": model.state_dict(),
            "model_config": model.config,
            "optimizer": torch.optim.AdamW(model.parameters()).state_dict(),
            "codebook_health": old_snapshot,
        },
        legacy_path,
    )

    # Every post-resume evaluation is worse: the recovered legacy selection
    # must keep the old file untouched.
    worse = _health(collision=0.6, min_usage=0.4)
    _scripted_health(monkeypatch, [worse, worse])
    rt.train(**_base_train_kwargs(
        save_dir, iterations=6, eval_every=2,
        pretrained_rqvae_path=legacy_path,
    ))
    kept = torch.load(legacy_path, map_location="cpu", weights_only=False)
    # No better candidate -> the legacy file is never rewritten, so it keeps
    # its original on-disk format. Selection state is nevertheless recovered:
    restored_key, restored_health, _ = rt.restore_selection_state(kept, 0.8)
    assert restored_key == rt.health_selection_key(old_snapshot, 0.8)
    assert restored_health["collision_rate"] == pytest.approx(0.15)

    payload = _load_json(os.path.join(save_dir, "results.json"))
    assert payload["metrics"]["collision_rate"] == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# Epoch-mode integration tests
# ---------------------------------------------------------------------------

def test_epoch_resume_restores_progress_and_best_snapshot(
    tmp_path, monkeypatch, single_process_loaders,
):
    good = _health(collision=0.20, min_usage=1.0)
    good2 = _health(collision=0.15, min_usage=1.0)
    bad = _health(collision=0.55, min_usage=0.3)
    calls, values = _scripted_health(monkeypatch, [good, good2])
    # First run evaluates epochs 0 and 1 (epoch 1 is strictly better and
    # wins). Resumed run evaluates epochs 2 and 3, both worse.
    values.extend([bad, bad])

    save_dir = str(tmp_path / "run")
    # 2 epochs, eval every epoch -> two evaluations in the first run.
    rt.train(**_base_train_kwargs(
        save_dir, epochs=2, eval_every=1,
    ))
    assert calls["n"] == 2
    best_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    before = torch.load(best_path, map_location="cpu", weights_only=False)
    assert before["epoch"] == 1  # second epoch strictly better wins
    first_weights = {k: v.clone() for k, v in before["model"].items()}

    # Resume for two more epochs; every new candidate is worse.
    rt.train(**_base_train_kwargs(
        save_dir, epochs=4, eval_every=1,
        pretrained_rqvae_path=best_path,
    ))
    after = torch.load(best_path, map_location="cpu", weights_only=False)
    for name, tensor in first_weights.items():
        assert torch.equal(after["model"][name], tensor), name
    assert after[rt._BEST_HEALTH_FIELD]["collision_rate"] == \
        pytest.approx(0.15)

    # Resume progress: checkpoint recorded epoch 1, so run-2 starts at epoch 2.
    assert os.path.isfile(os.path.join(save_dir, "checkpoint_epoch_3.pt"))

    payload = _load_json(os.path.join(save_dir, "results.json"))
    assert payload["metrics"]["collision_rate"] == pytest.approx(0.15)
    assert payload["metrics"]["min_codebook_usage"] == pytest.approx(1.0)


def test_epoch_resume_from_bare_legacy_checkpoint_starts_fresh(
    tmp_path, monkeypatch, single_process_loaders,
):
    model = RqVae(
        input_dim=6, embed_dim=4, hidden_dims=[8], codebook_size=4,
        codebook_kmeans_init=False, n_layers=2, n_cat_features=0,
        codebook_mode=QuantizeForwardMode.STE,
        codebook_last_layer_mode=QuantizeForwardMode.STE,
    )
    save_dir = str(tmp_path / "run")
    os.makedirs(save_dir, exist_ok=True)
    legacy_path = os.path.join(save_dir, "legacy.pt")
    torch.save({"model": model.state_dict()}, legacy_path)

    _scripted_health(monkeypatch, [_health(collision=0.2, min_usage=1.0)])
    # No "epoch"/"iter" key -> training restarts from epoch 0 without error.
    rt.train(**_base_train_kwargs(
        save_dir, epochs=1, eval_every=1,
        pretrained_rqvae_path=legacy_path,
    ))
    best_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    assert os.path.isfile(best_path)
    written = torch.load(best_path, map_location="cpu", weights_only=False)
    assert written["epoch"] == 0
    assert written["best_health_key"] is not None


def test_iter_resume_upgrades_legacy_file_when_better_candidate_appears(
    tmp_path, monkeypatch, single_process_loaders,
):
    # Legacy selection is below the gate (candidate-tier). A resumed run that
    # reaches a healthy checkpoint must rewrite the file in the new format.
    weak = _health(collision=0.40, min_usage=0.4)
    strong = _health(collision=0.10, min_usage=1.0)
    _, values = _scripted_health(monkeypatch, [strong])
    assert values  # one evaluation during the resumed run

    model = RqVae(
        input_dim=6, embed_dim=4, hidden_dims=[8], codebook_size=4,
        codebook_kmeans_init=False, n_layers=2, n_cat_features=0,
        codebook_mode=QuantizeForwardMode.STE,
        codebook_last_layer_mode=QuantizeForwardMode.STE,
    )
    save_dir = str(tmp_path / "run")
    os.makedirs(save_dir, exist_ok=True)
    candidate_path = os.path.join(save_dir, "checkpoint_best_candidate.pt")
    torch.save(
        {
            "iter": 1,
            "model": model.state_dict(),
            "model_config": model.config,
            "optimizer": torch.optim.AdamW(model.parameters()).state_dict(),
            "codebook_health": weak,
        },
        candidate_path,
    )

    rt.train(**_base_train_kwargs(
        save_dir, iterations=4, eval_every=2,
        pretrained_rqvae_path=candidate_path,
    ))

    # The healthy replacement is written under the healthy filename and the
    # weak candidate file must no longer masquerade as the selected best.
    healthy_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    assert os.path.isfile(healthy_path)
    written = torch.load(healthy_path, map_location="cpu", weights_only=False)
    assert written["best_health_key"] == rt.health_selection_key(strong, 0.8)
    assert written[rt._BEST_HEALTH_FIELD]["min_codebook_usage"] == \
        pytest.approx(1.0)
    assert written["best_metrics"]["collision_rate"] == pytest.approx(0.10)

    payload = _load_json(os.path.join(save_dir, "results.json"))
    assert payload["metrics"]["collision_rate"] == pytest.approx(0.10)
    assert payload["metrics"]["min_codebook_usage"] == pytest.approx(1.0)


def test_checkpoint_best_metrics_round_trip_across_resume(
    tmp_path, monkeypatch, single_process_loaders,
):
    snapshot = _health(collision=0.12, min_usage=1.0)
    _scripted_health(monkeypatch, [snapshot])
    save_dir = str(tmp_path / "run")
    rt.train(**_base_train_kwargs(
        save_dir, iterations=2, eval_every=2,
    ))
    best_path = os.path.join(save_dir, "checkpoint_best_health.pt")
    written = torch.load(best_path, map_location="cpu", weights_only=False)
    # New-format checkpoints carry the full results.json metric block.
    assert written["best_metrics"]["collision_rate"] == pytest.approx(0.12)
    assert "eval_total_loss" in written["best_metrics"]

    key, health, metrics = rt.restore_selection_state(written, 0.8)
    assert key == written["best_health_key"]
    assert metrics["eval_total_loss"] == \
        written["best_metrics"]["eval_total_loss"]
    assert health["min_codebook_usage"] == pytest.approx(1.0)
