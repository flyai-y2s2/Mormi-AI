from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/deploy.yml"
DEPLOY_SCRIPT = ROOT / "deploy/ncp-deploy.sh"


def _workflow() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _deploy_script() -> str:
    return DEPLOY_SCRIPT.read_text(encoding="utf-8")


def test_v2_copy_is_migrated_and_prewarmed_before_candidate_start() -> None:
    deploy = _deploy_script()

    migration = deploy.index("python scripts/migrate_database.py")
    prewarm = deploy.index("python scripts/prewarm_dialogue_v2_copy.py")
    provider_smoke = deploy.index("python scripts/smoke_dialogue_v2_models.py")
    candidate = deploy.index("--name mormi-ai-candidate")
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert migration < prewarm < provider_smoke < candidate < live_removal
    assert "MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6" in deploy
    assert "MORMI_STABLE_COPY_EFFORT=low" in deploy
    assert "MORMI_STABLE_COPY_TIMEOUT_SECONDS=20" in deploy
    assert "for PREWARM_ATTEMPT in 1 2 3" in deploy
    assert 'if [ "${PREWARM_ATTEMPT}" -lt 3 ]' in deploy
    assert "sleep 12" in deploy
    assert "Stable-copy prewarm did not produce all 45 validated ready artifacts" in deploy
    assert "for MODEL_SMOKE_ATTEMPT in 1 2 3" in deploy
    assert 'if [ "${MODEL_SMOKE_ATTEMPT}" -lt 3 ]' in deploy
    assert "Sonnet understanding and Haiku speaker smoke failed all attempts" in deploy
    # A stale host env file must not revive cache artifacts accepted by the
    # weaker pre-firewall validator in prewarm, candidate, live, rollback, or worker.
    assert deploy.count(
        "MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2"
    ) == 7


def test_v2_canary_requires_candidate_and_rollback_reader_capabilities() -> None:
    deploy = _deploy_script()

    capability_check = deploy.index(
        'candidate does not advertise the verdict-v1 reader/runtime capability'
    )
    rollback_check = deploy.index(
        "V2 canary activation requires a snapshot-compatible verdict-v1 rollback image"
    )
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert capability_check < rollback_check < live_removal
    assert "previous_supports_v2" in deploy
    assert '"dialogue-v3-snapshot-reader-v1"' in deploy
    assert '"dialogue-v2-snapshot-reader-v1"' not in deploy
    assert (
        "candidate cannot read the pinned home and life conversation snapshots"
        in deploy
    )
    assert "candidate_canary_percent" in deploy
    assert "MORMI_DIALOGUE_V2_CANARY_PERCENT=0" in deploy


def test_candidate_requires_a_configured_llm_even_when_copy_cache_is_warm() -> None:
    deploy = _deploy_script()

    llm_check = deploy.index('if ! health_matches_claude_configuration "${candidate_health}"; then')
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert "EXPECTED_LLM_CONFIGURED=true" in deploy
    assert "llm_configured" in deploy
    assert llm_check < live_removal


def test_pilot_without_claude_disables_new_v2_assignments_and_provider_calls() -> None:
    deploy = _deploy_script()
    provider_gate = deploy.index('if [ "${EXPECTED_LLM_CONFIGURED}" = true ]; then')
    candidate_start = deploy.index("--name mormi-ai-candidate")
    provider_checks = deploy[provider_gate:candidate_start]

    assert 'case "$(env_value MORMI_PILOT_WITHOUT_CLAUDE)" in' in deploy
    assert "CLAUDE_ARGS=(-e MORMI_ANTHROPIC_API_KEY=)" in deploy
    assert 'if [ "${EXPECTED_LLM_CONFIGURED}" = false ]; then\n' \
        "  DIALOGUE_V2_CANARY_PERCENT_OVERRIDE=0" in deploy
    for check in (
        "scripts/prewarm_dialogue_v2_copy.py",
        "scripts/smoke_dialogue_v2_models.py",
        "scripts/smoke_prompt_cache.py",
    ):
        assert deploy.count(check) == 1
        assert check in provider_checks.split("\nelse\n", 1)[0]
    assert 'health_matches_claude_configuration "${live_health}"' in deploy
    assert deploy.count('"${CLAUDE_ARGS[@]}"') == 6


def test_prompt_cache_is_smoked_gated_and_persisted_before_live_switch() -> None:
    deploy = _deploy_script()

    model_smoke = deploy.index("python scripts/smoke_dialogue_v2_models.py")
    cache_smoke = deploy.index("python scripts/smoke_prompt_cache.py")
    candidate = deploy.index("--name mormi-ai-candidate")
    cache_gate = deploy.index(
        "candidate prompt-cache configuration does not match the release contract"
    )
    cache_persist = deploy.index("MORMI_PROMPT_CACHING_ENABLED \\\n  true")
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert model_smoke < cache_smoke < candidate < cache_gate < cache_persist < live_removal
    assert "MORMI_PROMPT_CACHING_ENABLED=true" in deploy
    assert "MORMI_PROMPT_CACHE_TTL=5m" in deploy
    assert 'MORMI_PROMPT_CACHE_STAGES=["understanding_v2"]' in deploy
    assert 'MORMI_PROMPT_CACHE_STAGES=["understanding_v2", "speaker_v2"]' not in deploy
    assert deploy.count('"${PROMPT_CACHE_ARGS[@]}"') == 5
    assert "Anthropic prompt-cache write/read smoke failed all attempts" in deploy
    assert 'true|5m|understanding_v2' in deploy


def test_candidate_health_exposes_and_gates_effective_rollout_configuration() -> None:
    deploy = _deploy_script()

    environment_gate = deploy.index(
        "candidate is not using the production environment profile"
    )
    runtime_gate = deploy.index("candidate effective runtime is not verdict-v1")
    canary_gate = deploy.index(
        "candidate health does not match its effective V2 canary percent"
    )
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert environment_gate < runtime_gate < canary_gate < live_removal
    assert '"environment"[[:space:]]*:[[:space:]]*"production"' in deploy
    assert (
        '"runtime_contract_version"[[:space:]]*:[[:space:]]*"verdict-v1"'
        in deploy
    )
    assert "dialogue_v2_canary_percent" in deploy
    # Host-owned env files may predate the production profile setting. Every
    # database/model/runtime container must receive the explicit production
    # boundary; only the model-file preflight runs without application settings.
    assert deploy.count("MORMI_ENVIRONMENT=production") == 10


def test_live_deploy_enables_and_gates_star_note_delivery_without_exposing_the_key() -> None:
    deploy = _deploy_script()

    secret_check = deploy.index("for key in MORMI_OBSERVATION_INGEST_URL")
    configuration = deploy.index('configure_star_note_delivery "${IMAGE_URI}"')
    live_start = deploy.index("--name mormi-ai \\", configuration)
    live_gate = deploy.index("live API did not enable star-note delivery")

    assert secret_check < configuration < live_start < live_gate
    assert 'if [ -z "$(env_value "${key}")" ]; then' in deploy
    assert 'echo "${key} is not set in secrets/ai.env"' in deploy
    assert "secrets.MORMI_OBSERVATION_INGEST_KEY" not in _workflow()
    assert "MORMI_STAR_NOTE_EVENTS_ENABLED true" in deploy
    assert '--env-file "${RUNTIME_ENV_FILE}"' in deploy[live_start:live_gate]
    assert '"observation_ingest_enabled"[[:space:]]*:[[:space:]]*true' in deploy
    assert '"star_note_events_enabled"[[:space:]]*:[[:space:]]*true' in deploy
    assert "echo \"${OBSERVATION_INGEST_KEY}\"" not in deploy


def test_emergency_canary_zero_path_skips_build_migration_and_prewarm() -> None:
    workflow = _workflow()
    deploy = _deploy_script()
    job = workflow[workflow.index("  emergency-disable-v2:") : workflow.index("  test:")]
    start = deploy.index('if [ "${DEPLOY_ACTION:-deploy}" = disable-v2 ]; then')
    emergency = deploy[start : deploy.index("for key in MORMI_OBSERVATION_INGEST_URL", start)]

    assert "inputs.deployment_action == 'disable-v2'" in job
    assert 'deploy/request-ncp-deploy.sh ai "" disable-v2' in job
    assert "MORMI_DIALOGUE_V2_CANARY_PERCENT=0" in emergency
    assert "CURRENT_IMAGE" in emergency
    assert 'EMERGENCY_RUNTIME_CONTRACT_VERSION="legacy-v1"' in emergency
    assert 'EMERGENCY_RUNTIME_CONTRACT_VERSION="verdict-v1"' in emergency
    assert emergency.count(
        'MORMI_RUNTIME_CONTRACT_VERSION="${EMERGENCY_RUNTIME_CONTRACT_VERSION}"'
    ) == 2
    assert "docker build" not in job + emergency
    assert "scripts/migrate_database.py" not in emergency
    assert "scripts/prewarm_dialogue_v2_copy.py" not in emergency
    assert "scripts/smoke_dialogue_v2_models.py" not in emergency
    assert "effective_canary" in emergency
    assert "persist_mormi_env" in emergency
    assert (
        "persist_mormi_env \\\n"
        "    \"${CURRENT_IMAGE}\" \\\n"
        "    MORMI_DIALOGUE_V2_CANARY_PERCENT \\\n"
        "    0"
    ) in emergency
    assert '--env-file "${RUNTIME_ENV_FILE}"' in emergency


def test_manual_develop_deploy_can_pin_new_assignments_to_zero_percent() -> None:
    workflow = _workflow()
    deploy = _deploy_script()

    assert "dialogue_v2_canary_percent:" in workflow
    assert "github.event_name == 'workflow_dispatch'" in workflow
    assert "github.ref == 'refs/heads/develop'" in workflow
    assert "'{canary: $canary}'" in workflow
    assert 'deploy "${params}"' in workflow
    assert 'DIALOGUE_V2_CANARY_PERCENT_OVERRIDE="${DEPLOY_PARAM_CANARY:-}"' in deploy
    assert 'MORMI_DIALOGUE_V2_CANARY_PERCENT=${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE}' in deploy
    # Candidate, live and automatic rollback must all use the rollout-safe
    # effective value (forced zero during expand, requested value after contract).
    assert deploy.count('"${DEPLOY_CANARY_ARGS[@]}"') == 3
    env_persist = deploy.index(
        'PERSISTED_CANARY_PERCENT="0"'
    )
    candidate_gate = deploy.index(
        "candidate cannot read the pinned home and life conversation snapshots"
    )
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")
    assert candidate_gate < env_persist < live_removal


def test_scenario_identity_uses_two_phase_migration_and_reader_safe_rollback() -> None:
    deploy = _deploy_script()

    previous_reader = deploy.index(
        'grep -q \'"conversation-scenario-idempotency-reader-v1"\''
    )
    migration = deploy.index("python scripts/migrate_database.py")
    candidate = deploy.index("--name mormi-ai-candidate")
    phase_check = deploy.index(
        "candidate identity schema phase does not match the selected migration phase"
    )
    live_removal = deploy.index("docker rm -f mormi-ai 2>/dev/null")

    assert previous_reader < migration < candidate < phase_check < live_removal
    assert 'MIGRATION_TARGET="20260826_05"' in deploy
    assert 'MIGRATION_TARGET="head"' in deploy
    assert 'MORMI_DATABASE_MIGRATION_TARGET="${MIGRATION_TARGET}"' in deploy
    assert 'EXPECTED_IDENTITY_SCHEMA_PHASE="transition"' in deploy
    assert 'EXPECTED_IDENTITY_SCHEMA_PHASE="final"' in deploy
    assert "transition schema must keep newly created V2 conversations at canary 0" in deploy
    assert 'PERSISTED_CANARY_PERCENT="0"' in deploy


def test_live_api_persists_verdict_runtime_and_rollback_matches_previous_reader() -> None:
    deploy = _deploy_script()
    candidate_and_live = deploy[deploy.index("--name mormi-ai-candidate") :]

    # Candidate and live start as verdict readers even while assignment stays
    # at zero. The host source of truth is updated only after candidate gates;
    # an older rollback image is explicitly given the runtime it can read.
    assert candidate_and_live.count(
        "MORMI_RUNTIME_CONTRACT_VERSION=verdict-v1"
    ) >= 2
    assert 'ROLLBACK_RUNTIME_CONTRACT_VERSION="legacy-v1"' in deploy
    assert 'ROLLBACK_RUNTIME_CONTRACT_VERSION="verdict-v1"' in deploy
    assert (
        'MORMI_RUNTIME_CONTRACT_VERSION="${ROLLBACK_RUNTIME_CONTRACT_VERSION}"'
        in deploy
    )
    assert 'OVERRIDES_FILE="${ENV_DIR}/overrides.env"' in deploy
    assert 'mv "${tmp}" "${OVERRIDES_FILE}"' in deploy
    assert 'mv "${tmp}" "${RUNTIME_ENV_FILE}"' in deploy
    assert (
        "persist_mormi_env \\\n"
        "    \"${IMAGE_URI}\" \\\n"
        "    MORMI_DIALOGUE_V2_CANARY_PERCENT \\\n"
        "    \"${PERSISTED_CANARY_PERCENT}\""
    ) in candidate_and_live
    assert (
        "persist_mormi_env \\\n"
        "  \"${IMAGE_URI}\" \\\n"
        "  MORMI_RUNTIME_CONTRACT_VERSION \\\n"
        "  verdict-v1"
    ) in candidate_and_live
    assert '>> "${RUNTIME_ENV_FILE}"' not in candidate_and_live
