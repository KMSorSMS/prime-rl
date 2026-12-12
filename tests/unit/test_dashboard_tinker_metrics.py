from pathlib import Path

import pytest

from prime_rl.dashboard.server import _augment_tinker_metric_row, is_run_dir


def test_is_run_dir_discovers_bare_tinker_metrics_jsonl(tmp_path: Path) -> None:
    run = tmp_path / "tinker_run"
    run.mkdir()
    assert not is_run_dir(run)
    (run / "metrics.jsonl").write_text('{"step": 0}\n')
    assert is_run_dir(run)


def test_augment_tinker_metric_row_sets_effective_and_all_reward_and_preserves_canonical() -> None:
    # Legacy row (bare grad_norm, optim/kl_sample_train_v2, optim/entropy without sample_nll)
    legacy = _augment_tinker_metric_row(
        {
            "step": 1,
            "env/all/reward/total": 0.75,
            "env/all/turns_per_episode": 3.0,
            "env/all/total_episodes": 4,
            "env/all/total_ob_tokens": 400,
            "env/all/total_ac_tokens": 200,
            "grad_norm": 0.42,
            "optim/entropy": 0.5,
            "optim/kl_sample_train_v1": -0.009,
            "optim/kl_sample_train_v2": 0.002,
            "time/total": 12.5,
        },
        scope="train/seta",
    )
    assert legacy["train/seta/effective/agent/reward/mean"] == 0.75
    assert legacy["train/seta/all/agent/reward/mean"] == 0.75
    assert legacy["train/seta/effective/num_turns/mean"] == 3.0
    assert legacy["train/seta/effective/num_total_tokens/mean"] == 150.0
    assert legacy["optim/grad_norm"] == 0.42
    assert legacy["entropy/all/mean"] == 0.5
    assert legacy["mismatch_kl/all/mean"] == 0.002
    assert legacy["kl_ent_ratio/mean"] == pytest.approx(0.004)
    assert legacy["time/step"] == 12.5

    # Modern row already emitting canonical keys must not be overwritten
    modern = _augment_tinker_metric_row(
        {
            "step": 2,
            "env/all/reward/total": 0.8,
            "optim/grad_norm": 0.3,
            "grad_norm": 99.0,
            "entropy/all/mean": 0.6,
            "optim/entropy": 0.4,
            "mismatch_kl/all/mean": 0.001,
            "optim/kl_sample_train_v1": 0.005,
            "optim/kl_sample_train_v2": 0.007,
            "kl_ent_ratio/mean": 0.001 / 0.6,
        },
        scope="train/seta",
    )
    assert modern["train/seta/effective/agent/reward/mean"] == 0.8
    assert modern["optim/grad_norm"] == 0.3
    assert modern["entropy/all/mean"] == 0.6
    assert modern["mismatch_kl/all/mean"] == 0.001
    assert modern["kl_ent_ratio/mean"] == 0.001 / 0.6


def test_augment_tinker_metric_row_never_aliases_signed_kl_v1() -> None:
    # Signed optim/kl_sample_train_v1 alone must never populate mismatch_kl/all/mean or kl_ent_ratio/mean
    for v1 in (-0.004, 0.004):
        row = _augment_tinker_metric_row(
            {
                "step": 1,
                "optim/entropy": 0.5,
                "optim/kl_sample_train_v1": v1,
            },
            scope="train/seta",
        )
        assert "mismatch_kl/all/mean" not in row
        assert "kl_ent_ratio/mean" not in row

    # When v2 is present alongside signed v1, only non-negative v2 is used as legacy fallback
    row_v2 = _augment_tinker_metric_row(
        {
            "step": 2,
            "optim/entropy": 0.5,
            "optim/kl_sample_train_v1": -0.004,
            "optim/kl_sample_train_v2": 0.006,
        },
        scope="train/seta",
    )
    assert row_v2["mismatch_kl/all/mean"] == 0.006
    assert row_v2["kl_ent_ratio/mean"] == pytest.approx(0.012)


def test_augment_tinker_metric_row_skips_entropy_alias_on_sample_nll_fallback() -> None:
    # When optim/entropy == optim/sample_nll, it is the sample_nll fallback, not exact Shannon entropy
    fallback = _augment_tinker_metric_row(
        {
            "step": 1,
            "optim/entropy": 0.42,
            "optim/sample_nll": 0.42,
            "optim/kl_sample_train_v2": 0.0021,
        },
        scope="train/seta",
    )
    assert "entropy/all/mean" not in fallback
    assert fallback["mismatch_kl/all/mean"] == 0.0021
    assert fallback["kl_ent_ratio/mean"] == pytest.approx(0.0021 / 0.42)

    # Distinct optim/entropy (exact Shannon entropy) is still aliased
    exact = _augment_tinker_metric_row(
        {
            "step": 2,
            "optim/entropy": 0.35,
            "optim/sample_nll": 0.42,
        },
        scope="train/seta",
    )
    assert exact["entropy/all/mean"] == 0.35


def test_augment_tinker_metric_row_aliases_streaming_train_step_time() -> None:
    streaming = _augment_tinker_metric_row(
        {
            "step": 1,
            "time/do_train_step_streaming_and_get_sampling_client": 8.25,
        },
        scope="train/seta",
    )
    assert streaming["time/train_step"] == 8.25

    # Non-streaming key takes precedence when both are present (including 0.0)
    both = _augment_tinker_metric_row(
        {
            "step": 2,
            "time/do_train_step_and_get_sampling_client": 0.0,
            "time/do_train_step_streaming_and_get_sampling_client": 8.25,
        },
        scope="train/seta",
    )
    assert both["time/train_step"] == 0.0

    # Canonical time/train_step is never overwritten
    canonical = _augment_tinker_metric_row(
        {
            "step": 3,
            "time/train_step": 5.0,
            "time/do_train_step_streaming_and_get_sampling_client": 8.25,
        },
        scope="train/seta",
    )
    assert canonical["time/train_step"] == 5.0


def test_bare_tinker_run_exposes_config_and_fingerprint(tmp_path: Path, monkeypatch) -> None:
    import json
    from prime_rl.dashboard import server

    run = tmp_path / "tinker_run"
    run.mkdir()
    (run / "metrics.jsonl").write_text('{"step": 0}\n')
    (run / "config.json").write_text('{"model_name": "Qwen/Qwen3-1.7B", "seed": 42}\n')
    (run / "run_fingerprint.json").write_text('{"git": {"sha": "abc123"}}\n')

    monkeypatch.setattr(server, "output_dirs", [tmp_path])
    monkeypatch.setattr(server, "isolated", True)

    listing = server.list_configs("tinker_run")
    assert listing["files"] == ["resolved"]
    resolved = server.read_config("tinker_run", "resolved")
    doc = json.loads(resolved["content"])
    assert doc["config"]["model_name"] == "Qwen/Qwen3-1.7B"
    assert doc["run_fingerprint"]["git"]["sha"] == "abc123"
