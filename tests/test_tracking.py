import pytest

from src.tracking.mlflow_tracker import _metric_name, _tag_map


def test_mlflow_metric_names_replace_at_signs() -> None:
    assert _metric_name("train/hits@1") == "train/hits_at_1"
    assert _metric_name("test/ndcg@10") == "test/ndcg_at_10"


def test_mlflow_metric_names_keep_valid_names() -> None:
    assert _metric_name("val/roc_auc") == "val/roc_auc"
    assert _metric_name("train/loss") == "train/loss"


def test_mlflow_metric_names_replace_other_invalid_characters() -> None:
    assert _metric_name("train/weird%metric") == "train/weird_metric"


def test_mlflow_tags_split_key_value_pairs() -> None:
    assert _tag_map(["model:hinsage", "plain"]) == {"model": "hinsage", "plain": "true"}


def test_mlflow_tracker_tags_the_group_and_description(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlflow

    from src.tracking.mlflow_tracker import MLFlowTracker

    started: dict[str, object] = {}
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(
        mlflow,
        "start_run",
        lambda **kwargs: started.update(kwargs) or None,
    )

    MLFlowTracker(
        experiment_name="exp",
        tracking_uri="sqlite:///test.db",
        run_name="run",
        group="my_group",
        group_description="my description",
    )

    assert started["tags"] == {
        "sweep_group": "my_group",
        "sweep_description": "my description",
    }
