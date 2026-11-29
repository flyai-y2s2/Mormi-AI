#!/bin/bash
# Runs on the NCP AI VM through mormi-deploy-agent (see Mormi-INFRA/deploy).
# The agent has already pulled IMAGE_URI and written MORMI_ENV_FILE from the deploy bucket.
#
#   DEPLOY_ACTION=deploy      sync the ladder model, migrate, prewarm, smoke-test, verify a
#                             candidate, then replace mormi-ai and mormi-ladder-worker
#   DEPLOY_ACTION=disable-v2  restart the running image with new V2 assignments disabled
#
# The agent overwrites mormi.env on every request, so values that must survive later
# deploys (canary percent, runtime contract, star-note switch) go to overrides.env.
# Containers read runtime.env, which is mormi.env with overrides.env applied on top.
set -euo pipefail

: "${IMAGE_URI:?}" "${MORMI_ENV_FILE:?}"
ENV_DIR="$(dirname "${MORMI_ENV_FILE}")"
OVERRIDES_FILE="${ENV_DIR}/overrides.env"
RUNTIME_ENV_FILE="${ENV_DIR}/runtime.env"
MODEL_ROOT=/opt/mormi/models
MODEL_NAME=ladder-v2
MODEL_BUCKET="${MODEL_BUCKET:-mormi-pilot-models}"

env_value() {
  awk -F= -v key="$1" '$1 == key {sub(/^[^=]*=/, ""); print; exit}' "${RUNTIME_ENV_FILE}"
}

build_runtime_env() {
  local tmp
  touch "${OVERRIDES_FILE}"
  chmod 600 "${OVERRIDES_FILE}"
  tmp="$(mktemp "${ENV_DIR}/.runtime.env.XXXXXX")"
  awk -F= 'FILENAME == ARGV[1] { if ($0 ~ /^[A-Za-z_][A-Za-z0-9_]*=/) overridden[$1] = 1; next }
           !($1 in overridden)' "${OVERRIDES_FILE}" "${MORMI_ENV_FILE}" > "${tmp}"
  grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "${OVERRIDES_FILE}" >> "${tmp}" || true
  chmod 600 "${tmp}"
  mv "${tmp}" "${RUNTIME_ENV_FILE}"
}

# Same arguments as the former EC2 helper; the image is no longer needed to edit the file.
persist_mormi_env() {
  local key="$2" value="$3" tmp
  tmp="$(mktemp "${ENV_DIR}/.overrides.env.XXXXXX")"
  grep -v -E "^${key}=" "${OVERRIDES_FILE}" > "${tmp}" || true
  printf '%s=%s\n' "${key}" "${value}" >> "${tmp}"
  chmod 600 "${tmp}"
  mv "${tmp}" "${OVERRIDES_FILE}"
  build_runtime_env
}

# Star-note delivery settings now come from secrets/ai.env; open the outbox only after the gates.
configure_star_note_delivery() {
  persist_mormi_env "$1" MORMI_STAR_NOTE_EVENTS_ENABLED true
}

# model_get <object> <output-file> prints the HTTP code. Keys come from the agent environment.
model_get() {
  printf 'user = "%s:%s"\n' "${NCP_ACCESS_KEY}" "${NCP_SECRET_KEY}" \
    | curl -K - -sS --max-time 600 -w '%{http_code}' -o "$2" \
      --aws-sigv4 "aws:amz:${OBJECT_STORAGE_REGION:-kr-standard}:s3" \
      "${OBJECT_STORAGE_ENDPOINT:-https://kr.object.ncloudstorage.com}/${MODEL_BUCKET}/$1" || true
}

# The model bucket holds ladder-v2.tar.gz (containing ladder-v2/model-manifest.json and
# ladder-v2/model/) and ladder-v2.tar.gz.sha256. A new archive is checked with the new
# image before it replaces the model on disk.
sync_ladder_model() {
  local marker="${MODEL_ROOT}/.${MODEL_NAME}.sha256"
  local staged="${MODEL_ROOT}/.${MODEL_NAME}.new"
  local tmpdir code remote_sha local_sha
  tmpdir="$(mktemp -d)"
  code="$(model_get "${MODEL_NAME}.tar.gz.sha256" "${tmpdir}/sha256")"
  if [ "${code}" != 200 ]; then
    rm -rf "${tmpdir}"
    if [ -d "${MODEL_ROOT}/${MODEL_NAME}/model" ]; then
      echo "model checksum not found in ${MODEL_BUCKET} (HTTP ${code}); keeping the local model"
      return 0
    fi
    echo "no local model and ${MODEL_NAME}.tar.gz.sha256 is missing in ${MODEL_BUCKET} (HTTP ${code})"
    exit 1
  fi
  remote_sha="$(awk '{print $1; exit}' "${tmpdir}/sha256")"
  if [[ ! "${remote_sha}" =~ ^[0-9a-f]{64}$ ]]; then
    rm -rf "${tmpdir}"
    echo "${MODEL_NAME}.tar.gz.sha256 does not start with a SHA-256 hash"
    exit 1
  fi
  local_sha="$(cat "${marker}" 2>/dev/null || true)"
  if [ "${remote_sha}" = "${local_sha}" ] && [ -d "${MODEL_ROOT}/${MODEL_NAME}/model" ]; then
    rm -rf "${tmpdir}"
    echo "ladder model is current (${remote_sha:0:12})"
    return 0
  fi

  echo "downloading ${MODEL_NAME}.tar.gz (${remote_sha:0:12})"
  code="$(model_get "${MODEL_NAME}.tar.gz" "${tmpdir}/model.tar.gz")"
  if [ "${code}" != 200 ]; then
    rm -rf "${tmpdir}"
    echo "model download failed with HTTP ${code}"
    exit 1
  fi
  if ! printf '%s  %s\n' "${remote_sha}" "${tmpdir}/model.tar.gz" | sha256sum -c --quiet -; then
    rm -rf "${tmpdir}"
    echo "model archive does not match ${MODEL_NAME}.tar.gz.sha256"
    exit 1
  fi
  install -d -m 0755 "${MODEL_ROOT}"
  rm -rf "${staged}"
  mkdir -p "${staged}"
  tar -xzf "${tmpdir}/model.tar.gz" -C "${staged}"
  rm -rf "${tmpdir}"
  if [ ! -d "${staged}/${MODEL_NAME}/model" ]; then
    rm -rf "${staged}"
    echo "model archive must contain ${MODEL_NAME}/model"
    exit 1
  fi
  if ! docker run --rm -v "${staged}:/opt/mormi/staged:ro" "${IMAGE_URI}" \
    python scripts/check_ladder_runtime.py --model-dir "/opt/mormi/staged/${MODEL_NAME}/model"; then
    rm -rf "${staged}"
    echo "the new model failed the runtime check; the current model was kept"
    exit 1
  fi
  rm -rf "${MODEL_ROOT}/.${MODEL_NAME}.old"
  if [ -d "${MODEL_ROOT}/${MODEL_NAME}" ]; then
    mv "${MODEL_ROOT}/${MODEL_NAME}" "${MODEL_ROOT}/.${MODEL_NAME}.old"
  fi
  mv "${staged}/${MODEL_NAME}" "${MODEL_ROOT}/${MODEL_NAME}"
  rm -rf "${staged}" "${MODEL_ROOT}/.${MODEL_NAME}.old"
  printf '%s\n' "${remote_sha}" > "${marker}"
  echo "ladder model updated to ${remote_sha:0:12}"
}

build_runtime_env

CLAUDE_ARGS=()
EXPECTED_LLM_CONFIGURED=true
case "$(env_value MORMI_PILOT_WITHOUT_CLAUDE)" in
  ""|false) ;;
  true)
    CLAUDE_ARGS=(-e MORMI_ANTHROPIC_API_KEY=)
    EXPECTED_LLM_CONFIGURED=false
    ;;
  *)
    echo "MORMI_PILOT_WITHOUT_CLAUDE must be true or false" >&2
    exit 1
    ;;
esac

health_matches_claude_configuration() {
  printf '%s\n' "$1" \
    | grep -Eq "\"llm_configured\"[[:space:]]*:[[:space:]]*${EXPECTED_LLM_CONFIGURED}([,}])"
}

case "${DEPLOY_ACTION:-deploy}" in
  deploy|disable-v2) ;;
  *)
    echo "unsupported action: ${DEPLOY_ACTION}"
    exit 1
    ;;
esac

if [ "${DEPLOY_ACTION:-deploy}" = disable-v2 ]; then
  CURRENT_IMAGE="$(docker inspect --format '{{.Config.Image}}' mormi-ai 2>/dev/null || true)"
  if [ -z "${CURRENT_IMAGE}" ]; then
    echo "no running mormi-ai image is available for the V2 kill switch"
    exit 1
  fi
  current_health="$(curl -fsS http://localhost:8000/health 2>/dev/null || true)"
  EMERGENCY_RUNTIME_CONTRACT_VERSION="legacy-v1"
  if printf '%s' "${current_health}" | grep -q '"verdict-v1"'; then
    EMERGENCY_RUNTIME_CONTRACT_VERSION="verdict-v1"
  fi

  docker network create mormi-services 2>/dev/null || true
  docker rm -f mormi-ai-canary-zero 2>/dev/null || true
  docker run -d \
    --name mormi-ai-canary-zero \
    "${CLAUDE_ARGS[@]}" \
    --network mormi-services \
    --env-file "${RUNTIME_ENV_FILE}" \
    -e MORMI_ENVIRONMENT=production \
    -e MORMI_RUNTIME_CONTRACT_VERSION="${EMERGENCY_RUNTIME_CONTRACT_VERSION}" \
    -e MORMI_DIALOGUE_V2_CANARY_PERCENT=0 \
    -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
    -e MORMI_CLASSIFIER_EFFORT=low \
    -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
    -e MORMI_SPEAKER_EFFORT=low \
    -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
    -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
    -e MORMI_STABLE_COPY_EFFORT=low \
    -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
    -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
    -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
    -p 127.0.0.1:18000:8000 \
    --log-opt max-size=10m \
    --log-opt max-file=5 \
    "${CURRENT_IMAGE}"

  candidate_ready=""
  for _ in $(seq 1 30); do
    if curl -fsS -o /dev/null http://localhost:18000/health 2>/dev/null; then
      candidate_ready="yes"
      break
    fi
    if ! docker ps --format '{{.Names}}' | grep -q '^mormi-ai-canary-zero$'; then
      break
    fi
    sleep 2
  done
  if [ -z "${candidate_ready}" ]; then
    echo "canary-zero candidate failed; the current live API was not replaced"
    docker logs --tail=200 mormi-ai-canary-zero || true
    docker rm -f mormi-ai-canary-zero 2>/dev/null || true
    exit 1
  fi

  candidate_canary="$(docker exec mormi-ai-canary-zero \
    python -c 'from mormi_api.settings import get_settings; print(get_settings().dialogue_v2_canary_percent)')"
  if [ "${candidate_canary}" -ne 0 ]; then
    echo "canary-zero candidate did not apply the emergency override"
    docker rm -f mormi-ai-canary-zero
    exit 1
  fi

  persist_mormi_env \
    "${CURRENT_IMAGE}" \
    MORMI_DIALOGUE_V2_CANARY_PERCENT \
    0

  docker rm -f mormi-ai-canary-zero
  docker rm -f mormi-ai
  docker run -d \
    --name mormi-ai \
    "${CLAUDE_ARGS[@]}" \
    --restart unless-stopped \
    --network mormi-services \
    --env-file "${RUNTIME_ENV_FILE}" \
    -e MORMI_ENVIRONMENT=production \
    -e MORMI_RUNTIME_CONTRACT_VERSION="${EMERGENCY_RUNTIME_CONTRACT_VERSION}" \
    -e MORMI_DIALOGUE_V2_CANARY_PERCENT=0 \
    -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
    -e MORMI_CLASSIFIER_EFFORT=low \
    -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
    -e MORMI_SPEAKER_EFFORT=low \
    -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
    -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
    -e MORMI_STABLE_COPY_EFFORT=low \
    -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
    -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
    -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
    -p 8000:8000 \
    --log-opt max-size=10m \
    --log-opt max-file=5 \
    "${CURRENT_IMAGE}"

  api_ready=""
  for _ in $(seq 1 30); do
    if curl -fsS -o /dev/null http://localhost:8000/health 2>/dev/null; then
      api_ready="yes"
      break
    fi
    sleep 2
  done
  if [ -z "${api_ready}" ]; then
    echo "current image failed to restart with canary zero"
    docker logs --tail=200 mormi-ai || true
    exit 1
  fi
  effective_canary="$(docker exec mormi-ai \
    python -c 'from mormi_api.settings import get_settings; print(get_settings().dialogue_v2_canary_percent)')"
  if [ "${effective_canary}" -ne 0 ]; then
    echo "live API did not apply canary zero"
    exit 1
  fi
  echo "new V2 assignments are disabled"
  exit 0
fi

# Fail before any change when star-note delivery settings are missing from secrets/ai.env.
for key in MORMI_OBSERVATION_INGEST_URL MORMI_OBSERVATION_INGEST_KEY; do
  if [ -z "$(env_value "${key}")" ]; then
    echo "${key} is not set in secrets/ai.env"
    exit 1
  fi
done

DIALOGUE_V2_CANARY_PERCENT_OVERRIDE="${DEPLOY_PARAM_CANARY:-}"
if [ "${EXPECTED_LLM_CONFIGURED}" = false ]; then
  DIALOGUE_V2_CANARY_PERCENT_OVERRIDE=0
fi

CANARY_ARGS=()
if [ -n "${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE:-}" ]; then
  case "${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE}" in
    0|1|5|10|25|50|100) ;;
    *)
      echo "invalid manual dialogue V2 canary percent"
      exit 1
      ;;
  esac
  CANARY_ARGS=(
    -e
    "MORMI_DIALOGUE_V2_CANARY_PERCENT=${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE}"
  )
fi

PROMPT_CACHE_ARGS=(
  -e
  MORMI_PROMPT_CACHING_ENABLED=true
  -e
  MORMI_PROMPT_CACHE_TTL=5m
  -e
  'MORMI_PROMPT_CACHE_STAGES=["understanding_v2"]'
)


sync_ladder_model

# 운영 모델을 새 이미지에서 먼저 검증합니다. 실패하면 기존 서비스는 유지됩니다.
docker run --rm \
  -v /opt/mormi/models:/opt/mormi/models:ro \
  "${IMAGE_URI}" \
  python scripts/check_ladder_runtime.py \
    --model-dir /opt/mormi/models/ladder-v2/model

# 서비스용 Docker network 생성
docker network create mormi-services 2>/dev/null || true

# Scenario-scoped idempotency is an expand-contract rollout. The
# first deploy keeps the old unique key and installs only the reader;
# a later deploy may contract it after the live rollback image
# explicitly advertises that reader capability.
PREVIOUS_IMAGE="$(docker inspect --format '{{.Config.Image}}' mormi-ai 2>/dev/null || true)"
previous_health="$(curl -fsS http://localhost:8000/health 2>/dev/null || true)"
previous_supports_scenario_identity=""
if printf '%s' "${previous_health}" \
  | grep -q '"conversation-scenario-idempotency-reader-v1"'; then
  previous_supports_scenario_identity="yes"
fi
previous_supports_v2=""
if printf '%s' "${previous_health}" | grep -q '"verdict-v1"' \
  && printf '%s' "${previous_health}" \
    | grep -q '"dialogue-v3-snapshot-reader-v1"'; then
  previous_supports_v2="yes"
fi
ROLLBACK_RUNTIME_CONTRACT_VERSION="legacy-v1"
if [ -n "${previous_supports_v2}" ]; then
  ROLLBACK_RUNTIME_CONTRACT_VERSION="verdict-v1"
fi

MIGRATION_TARGET="20260826_05"
EXPECTED_IDENTITY_SCHEMA_PHASE="transition"
DEPLOY_CANARY_ARGS=(
  -e
  "MORMI_DIALOGUE_V2_CANARY_PERCENT=0"
)
if [ -z "${PREVIOUS_IMAGE}" ] \
  || [ -n "${previous_supports_scenario_identity}" ]; then
  MIGRATION_TARGET="head"
  EXPECTED_IDENTITY_SCHEMA_PHASE="final"
  DEPLOY_CANARY_ARGS=("${CANARY_ARGS[@]}")
fi

# Apply only the phase that the current rollback reader can tolerate.
# A migration failure leaves the current API in service.
docker run --rm \
  --network mormi-services \
  --env-file "${RUNTIME_ENV_FILE}" \
  -e MORMI_ENVIRONMENT=production \
  -e MORMI_RUNTIME_CONTRACT_VERSION=legacy-v1 \
  -e MORMI_DATABASE_MIGRATION_TARGET="${MIGRATION_TARGET}" \
  "${IMAGE_URI}" \
  python scripts/migrate_database.py

if [ "${EXPECTED_LLM_CONFIGURED}" = true ]; then
  # Stable copy is a deployment artifact, not a live child-request side
  # effect.  Prewarm every reviewed V2 slot after the additive migration;
  # any missing/invalid ready row blocks the candidate before traffic moves.
  # Provider latency and a single rejected draft are transient here: retry
  # the still-missing immutable rows, while keeping the final gate strict.
  # The cache backoff is at most eight seconds across these three attempts.
  PREWARM_READY=false
  for PREWARM_ATTEMPT in 1 2 3; do
    if docker run --rm \
      --network mormi-services \
      --env-file "${RUNTIME_ENV_FILE}" \
      -e MORMI_ENVIRONMENT=production \
      -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
      -e MORMI_STABLE_COPY_EFFORT=low \
      -e MORMI_STABLE_COPY_TIMEOUT_SECONDS=20 \
      -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
      -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
      "${IMAGE_URI}" \
      python scripts/prewarm_dialogue_v2_copy.py; then
      PREWARM_READY=true
      break
    fi
    if [ "${PREWARM_ATTEMPT}" -lt 3 ]; then
      sleep 12
    fi
  done
  if [ "${PREWARM_READY}" != "true" ]; then
    echo "Stable-copy prewarm did not produce all 45 validated ready artifacts" >&2
    exit 1
  fi

  # A warm copy cache does not exercise the live classifier or the
  # child-facing Haiku schema. Verify both provider roles with a
  # synthetic, PII-free contract before starting the candidate API.
  # A single provider-side availability failure must not force another
  # image build, but all bounded attempts must pass the exact schemas.
  MODEL_SMOKE_READY=false
  for MODEL_SMOKE_ATTEMPT in 1 2 3; do
    if docker run --rm \
      --network mormi-services \
      --env-file "${RUNTIME_ENV_FILE}" \
      -e MORMI_ENVIRONMENT=production \
      -e MORMI_RUNTIME_CONTRACT_VERSION=verdict-v1 \
      -e MORMI_DIALOGUE_V2_CANARY_PERCENT=0 \
      -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
      -e MORMI_CLASSIFIER_EFFORT=low \
      "${PROMPT_CACHE_ARGS[@]}" \
      -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
      -e MORMI_SPEAKER_EFFORT=low \
      -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
      "${IMAGE_URI}" \
      python scripts/smoke_dialogue_v2_models.py; then
      MODEL_SMOKE_READY=true
      break
    fi
    if [ "${MODEL_SMOKE_ATTEMPT}" -lt 3 ]; then
      sleep 5
    fi
  done
  if [ "${MODEL_SMOKE_READY}" != "true" ]; then
    echo "Sonnet understanding and Haiku speaker smoke failed all attempts" >&2
    exit 1
  fi

  # Prove that the selected static Sonnet system prefix is accepted and
  # reused by the provider before any candidate receives traffic.
  PROMPT_CACHE_SMOKE_READY=false
  for PROMPT_CACHE_SMOKE_ATTEMPT in 1 2 3; do
    if docker run --rm \
      --network mormi-services \
      --env-file "${RUNTIME_ENV_FILE}" \
      -e MORMI_ENVIRONMENT=production \
      -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
      "${PROMPT_CACHE_ARGS[@]}" \
      "${IMAGE_URI}" \
      python scripts/smoke_prompt_cache.py; then
      PROMPT_CACHE_SMOKE_READY=true
      break
    fi
    if [ "${PROMPT_CACHE_SMOKE_ATTEMPT}" -lt 3 ]; then
      sleep 5
    fi
  done
  if [ "${PROMPT_CACHE_SMOKE_READY}" != "true" ]; then
    echo "Anthropic prompt-cache write/read smoke failed all attempts" >&2
    exit 1
  fi
else
  echo "Pilot without Claude: skip live provider checks and keep new V2 assignments disabled"
fi

# 실제 API를 내리기 전에 동일한 환경의 후보 컨테이너를 먼저 확인합니다.
docker rm -f mormi-ai-candidate 2>/dev/null || true
docker run -d \
  --name mormi-ai-candidate \
  "${CLAUDE_ARGS[@]}" \
  --network mormi-services \
  --env-file "${RUNTIME_ENV_FILE}" \
  -e MORMI_ENVIRONMENT=production \
  -e MORMI_RUNTIME_CONTRACT_VERSION=verdict-v1 \
  "${DEPLOY_CANARY_ARGS[@]}" \
  -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
  -e MORMI_CLASSIFIER_EFFORT=low \
  "${PROMPT_CACHE_ARGS[@]}" \
  -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_SPEAKER_EFFORT=low \
  -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_EFFORT=low \
  -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
  -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
  -e MORMI_OBSERVATION_INGEST_URL= \
  -e MORMI_OBSERVATION_INGEST_KEY= \
  -p 127.0.0.1:18000:8000 \
  --log-opt max-size=10m \
  --log-opt max-file=5 \
  "${IMAGE_URI}"

candidate_ready=""
for _ in $(seq 1 30); do
  if curl -fsS -o /dev/null http://localhost:18000/health 2>/dev/null; then
    candidate_ready="yes"
    break
  fi
  if ! docker ps --format '{{.Names}}' | grep -q '^mormi-ai-candidate$'; then
    break
  fi
  sleep 2
done
if [ -z "${candidate_ready}" ]; then
  echo "candidate API health check failed; live API was not replaced"
  docker logs --tail=200 mormi-ai-candidate || true
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi

candidate_health="$(curl -fsS http://localhost:18000/health)"
if ! printf '%s' "${candidate_health}" | grep -q '"verdict-v1"'; then
  echo "candidate does not advertise the verdict-v1 reader/runtime capability"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! printf '%s' "${candidate_health}" \
  | grep -q '"dialogue-v3-snapshot-reader-v1"'; then
  echo "candidate cannot read the pinned home and life conversation snapshots"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! printf '%s' "${candidate_health}" \
  | grep -q '"conversation-scenario-idempotency-reader-v1"'; then
  echo "candidate cannot read the scenario-scoped conversation identity"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! printf '%s' "${candidate_health}" \
  | grep -Eq "\"conversation_identity_schema_phase\"[[:space:]]*:[[:space:]]*\"${EXPECTED_IDENTITY_SCHEMA_PHASE}\""; then
  echo "candidate identity schema phase does not match the selected migration phase"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! health_matches_claude_configuration "${candidate_health}"; then
  echo "candidate Claude configuration does not match the deployment mode"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! printf '%s' "${candidate_health}" \
  | grep -Eq '"environment"[[:space:]]*:[[:space:]]*"production"'; then
  echo "candidate is not using the production environment profile"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if ! printf '%s' "${candidate_health}" \
  | grep -Eq '"runtime_contract_version"[[:space:]]*:[[:space:]]*"verdict-v1"'; then
  echo "candidate effective runtime is not verdict-v1"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
candidate_canary_percent="$(docker exec mormi-ai-candidate \
  python -c 'from mormi_api.settings import get_settings; print(get_settings().dialogue_v2_canary_percent)')"
if ! printf '%s' "${candidate_health}" \
  | grep -Eq "\"dialogue_v2_canary_percent\"[[:space:]]*:[[:space:]]*${candidate_canary_percent}([,}])"; then
  echo "candidate health does not match its effective V2 canary percent"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if [ "${EXPECTED_IDENTITY_SCHEMA_PHASE}" = "transition" ] \
  && [ "${candidate_canary_percent}" -ne 0 ]; then
  echo "transition schema must keep newly created V2 conversations at canary 0"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
if [ "${candidate_canary_percent}" -gt 0 ] && [ -z "${previous_supports_v2}" ]; then
  echo "V2 canary activation requires a snapshot-compatible verdict-v1 rollback image"
  echo "deploy this image once with MORMI_DIALOGUE_V2_CANARY_PERCENT=0 first"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi
candidate_prompt_cache="$(docker exec mormi-ai-candidate \
  python -c 'from mormi_api.settings import get_settings; s=get_settings(); print(str(s.prompt_caching_enabled).lower() + "|" + s.prompt_cache_ttl + "|" + ",".join(sorted(s.prompt_cache_stages)))')"
if [ "${candidate_prompt_cache}" != "true|5m|understanding_v2" ]; then
  echo "candidate prompt-cache configuration does not match the release contract"
  docker rm -f mormi-ai-candidate 2>/dev/null || true
  exit 1
fi

# A manual canary override is an operational source-of-truth change,
# not a one-container flag. Persist it only after the candidate has
# passed every gate so the next automatic develop deployment cannot
# silently restore an older percentage from the env file.
PERSISTED_CANARY_PERCENT=""
if [ "${EXPECTED_IDENTITY_SCHEMA_PHASE}" = "transition" ]; then
  # Keep host-owned configuration safe across container recreation;
  # the second, contract-phase deploy must opt in again explicitly.
  PERSISTED_CANARY_PERCENT="0"
elif [ -n "${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE:-}" ]; then
  PERSISTED_CANARY_PERCENT="${DIALOGUE_V2_CANARY_PERCENT_OVERRIDE}"
fi
if [ -n "${PERSISTED_CANARY_PERCENT}" ]; then
  persist_mormi_env \
    "${IMAGE_URI}" \
    MORMI_DIALOGUE_V2_CANARY_PERCENT \
    "${PERSISTED_CANARY_PERCENT}"
fi
persist_mormi_env \
  "${IMAGE_URI}" \
  MORMI_RUNTIME_CONTRACT_VERSION \
  verdict-v1
persist_mormi_env \
  "${IMAGE_URI}" \
  MORMI_PROMPT_CACHING_ENABLED \
  true
persist_mormi_env \
  "${IMAGE_URI}" \
  MORMI_PROMPT_CACHE_TTL \
  5m
persist_mormi_env \
  "${IMAGE_URI}" \
  MORMI_PROMPT_CACHE_STAGES \
  '["understanding_v2"]'
# The BE contract is already deployed. Reuse its private ingest key
# without printing it, persist the container-network URL, and open
# the pending star-note outbox only after every candidate gate passes.
configure_star_note_delivery "${IMAGE_URI}"
docker rm -f mormi-ai-candidate

# 검증된 후보로 API를 교체합니다.
docker rm -f mormi-ai 2>/dev/null || true
docker run -d \
  --name mormi-ai \
  "${CLAUDE_ARGS[@]}" \
  --restart unless-stopped \
  --network mormi-services \
  --env-file "${RUNTIME_ENV_FILE}" \
  -e MORMI_ENVIRONMENT=production \
  -e MORMI_RUNTIME_CONTRACT_VERSION=verdict-v1 \
  "${DEPLOY_CANARY_ARGS[@]}" \
  -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
  -e MORMI_CLASSIFIER_EFFORT=low \
  "${PROMPT_CACHE_ARGS[@]}" \
  -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_SPEAKER_EFFORT=low \
  -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_EFFORT=low \
  -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
  -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
  -p 8000:8000 \
  --log-opt max-size=10m \
  --log-opt max-file=5 \
  "${IMAGE_URI}"

api_ready=""
for _ in $(seq 1 30); do
  if curl -fsS -o /dev/null http://localhost:8000/health 2>/dev/null; then
    api_ready="yes"
    break
  fi
  if ! docker ps --format '{{.Names}}' | grep -q '^mormi-ai$'; then
    break
  fi
  sleep 2
done
if [ -z "${api_ready}" ]; then
  echo "new API failed after switch; restoring previous image"
  docker logs --tail=200 mormi-ai || true
  docker rm -f mormi-ai 2>/dev/null || true
  if [ -n "${PREVIOUS_IMAGE}" ]; then
    docker run -d \
      --name mormi-ai \
      "${CLAUDE_ARGS[@]}" \
      --restart unless-stopped \
      --network mormi-services \
      --env-file "${RUNTIME_ENV_FILE}" \
      -e MORMI_ENVIRONMENT=production \
      -e MORMI_RUNTIME_CONTRACT_VERSION="${ROLLBACK_RUNTIME_CONTRACT_VERSION}" \
      "${DEPLOY_CANARY_ARGS[@]}" \
      -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
      -e MORMI_CLASSIFIER_EFFORT=low \
      "${PROMPT_CACHE_ARGS[@]}" \
      -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
      -e MORMI_SPEAKER_EFFORT=low \
      -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
      -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
      -e MORMI_STABLE_COPY_EFFORT=low \
      -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
      -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
      -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=false \
      -p 8000:8000 \
      --log-opt max-size=10m \
      --log-opt max-file=5 \
      "${PREVIOUS_IMAGE}"
    rollback_ready=""
    for _ in $(seq 1 30); do
      if curl -fsS -o /dev/null http://localhost:8000/health 2>/dev/null; then
        rollback_ready="yes"
        break
      fi
      sleep 2
    done
    if [ -z "${rollback_ready}" ]; then
      echo "previous API image also failed health check"
      docker logs --tail=200 mormi-ai || true
    fi
  fi
  exit 1
fi

echo "health:"
live_health="$(curl -fsS http://localhost:8000/health)"
printf '%s\n' "${live_health}"
if ! health_matches_claude_configuration "${live_health}"; then
  echo "live API Claude configuration does not match the deployment mode"
  exit 1
fi
if ! printf '%s' "${live_health}" \
  | grep -Eq '"observation_ingest_enabled"[[:space:]]*:[[:space:]]*true' \
  || ! printf '%s' "${live_health}" \
    | grep -Eq '"star_note_events_enabled"[[:space:]]*:[[:space:]]*true'; then
  echo "live API did not enable star-note delivery"
  exit 1
fi

# 새 API가 정상인 경우에만 분석 워커를 교체합니다.
docker rm -f mormi-ladder-worker 2>/dev/null || true

docker run -d \
  --name mormi-ladder-worker \
  "${CLAUDE_ARGS[@]}" \
  --restart unless-stopped \
  --network mormi-services \
  --env-file "${RUNTIME_ENV_FILE}" \
  -e MORMI_ENVIRONMENT=production \
  -e MORMI_CLASSIFIER_MODEL=claude-sonnet-4-6 \
  -e MORMI_CLASSIFIER_EFFORT=low \
  -e MORMI_SPEAKER_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_SPEAKER_EFFORT=low \
  -e MORMI_REPORT_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_MODEL=claude-sonnet-4-6 \
  -e MORMI_STABLE_COPY_EFFORT=low \
  -e MORMI_STABLE_COPY_VALIDATOR_VERSION=stable-copy-validator-v2 \
  -e MORMI_STAR_NOTE_MODEL=claude-haiku-4-5-20251001 \
  -e MORMI_LADDER_MODEL_DIR=/opt/mormi/models/ladder-v2/model \
  -e MORMI_LADDER_ANALYSIS_WORKER_ENABLED=true \
  -e MORMI_LADDER_ANALYSIS_POLL_INTERVAL_SECONDS=2 \
  -e MORMI_LADDER_ANALYSIS_BATCH_SIZE=1 \
  -e MORMI_LADDER_ANALYSIS_LEASE_SECONDS=180 \
  -v /opt/mormi/models:/opt/mormi/models:ro \
  --log-opt max-size=10m \
  --log-opt max-file=5 \
  "${IMAGE_URI}" \
  python scripts/run_ladder_worker.py

sleep 5

if ! docker ps --format '{{.Names}}' | grep -q '^mormi-ladder-worker$'; then
  echo "ladder worker exited during startup"
  docker logs --tail=200 mormi-ladder-worker || true
  exit 1
fi

# 모델이 없던 이전 배포에서 실패한 작업만 한 번 되살립니다.
# idempotency key는 유지되므로 같은 학습을 새 작업으로 중복 생성하지 않습니다.
docker exec mormi-ladder-worker \
  python scripts/requeue_ladder_analyses.py --confirm

# 실행 중인 컨테이너가 쓰는 이미지는 남으므로 다음 배포의 롤백 대상은 지워지지 않습니다.
docker image prune -af >/dev/null

docker ps --filter name=mormi-ai --filter name=mormi-ladder-worker
