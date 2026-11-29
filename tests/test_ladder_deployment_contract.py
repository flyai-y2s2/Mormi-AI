from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = ROOT / "deploy/ncp-deploy.sh"


def test_runtime_image_installs_inference_dependencies() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert ".[postgres,inference]" in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile


def test_deployment_preflights_model_before_replacing_api() -> None:
    deploy = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    normal_deploy = deploy[deploy.index("\nsync_ladder_model\n") :]

    preflight = normal_deploy.index("scripts/check_ladder_runtime.py")
    replace_api = normal_deploy.index("docker rm -f mormi-ai")
    assert preflight < replace_api
    assert "/opt/mormi/models:/opt/mormi/models:ro" in normal_deploy


def test_deployment_separates_api_and_ladder_worker() -> None:
    deploy = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    live_start = deploy.index("docker rm -f mormi-ai 2>/dev/null")
    worker_start = deploy.index("--name mormi-ladder-worker")
    api = deploy[live_start:worker_start]
    worker = deploy[worker_start:]

    assert "--name mormi-ai " in api
    assert "MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false" in api
    assert "MORMI_LADDER_ANALYSIS_WORKER_ENABLED=true" in worker
    assert "MORMI_LADDER_ANALYSIS_POLL_INTERVAL_SECONDS=2" in worker
    assert "MORMI_LADDER_ANALYSIS_BATCH_SIZE=1" in worker
    assert "MORMI_LADDER_ANALYSIS_LEASE_SECONDS=180" in worker
    assert "python scripts/run_ladder_worker.py" in worker


def test_deployment_overrides_stale_dialogue_model_settings() -> None:
    deploy = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert deploy.count("MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6") >= 3
    assert deploy.count("MORMI_CLASSIFIER_EFFORT=low") >= 3
    assert deploy.count("MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001") >= 3
    assert deploy.count("MORMI_SPEAKER_EFFORT=low") >= 3
    assert deploy.count("MORMI_REPORT_MODEL=claude-sonnet-4-6") >= 3


def test_deployment_health_checks_candidate_before_removing_live_api() -> None:
    deploy = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    candidate = deploy.index("--name mormi-ai-candidate")
    health_check = deploy.index("candidate API health check failed")
    replace_api = deploy.index("docker rm -f mormi-ai 2>/dev/null")
    assert candidate < health_check < replace_api
    assert "PREVIOUS_IMAGE" in deploy


def test_deployment_migrates_database_before_candidate_and_live_replacement() -> None:
    deploy = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    normal_deploy = deploy[deploy.index("\nsync_ladder_model\n") :]
    network = normal_deploy.index("docker network create mormi-services")
    migration = normal_deploy.index("python scripts/migrate_database.py")
    candidate = normal_deploy.index("--name mormi-ai-candidate")
    replace_api = normal_deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert network < migration < candidate < replace_api
    assert '--env-file "${RUNTIME_ENV_FILE}"' in normal_deploy[network:migration]


def test_pull_requests_build_the_production_image() -> None:
    workflow = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "Docker production image" in workflow
    assert "github.event_name == 'pull_request'" in workflow


def test_worker_entrypoint_does_not_boot_the_http_application() -> None:
    worker_script = (ROOT / "scripts/run_ladder_worker.py").read_text(encoding="utf-8")

    assert "LadderAnalysisWorker" in worker_script
    assert "OutboxDispatcher" not in worker_script
    assert "uvicorn" not in worker_script
