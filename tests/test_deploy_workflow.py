from pathlib import Path


def test_deploy_requeues_model_failures_after_worker_starts() -> None:
    deploy = (Path(__file__).parents[1] / "deploy" / "ncp-deploy.sh").read_text(
        encoding="utf-8"
    )

    worker_start = deploy.index("--name mormi-ladder-worker")
    worker_check = deploy.index("ladder worker exited during startup")
    requeue = deploy.index("scripts/requeue_ladder_analyses.py --confirm")
    assert worker_start < worker_check < requeue
