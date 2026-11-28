#!/bin/bash
# Used by GitHub Actions: write a deploy request to the NCP deploy bucket and wait for the VM agent.
# Usage: request-ncp-deploy.sh <service> <image> [action] [params-json]
# Env: NCP_ACCESS_KEY, NCP_SECRET_KEY, DEPLOY_BUCKET, optional DEPLOY_WAIT_SECONDS.
set -euo pipefail

service="$1"
image="$2"
action="${3:-deploy}"
params="${4:-{\}}"
: "${NCP_ACCESS_KEY:?}" "${NCP_SECRET_KEY:?}" "${DEPLOY_BUCKET:?}"
endpoint="${OBJECT_STORAGE_ENDPOINT:-https://kr.object.ncloudstorage.com}"
wait_seconds="${DEPLOY_WAIT_SECONDS:-2700}"
request_id="${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}"

s3() {
  local method="$1" key="$2" file="$3" args=(-sS --max-time 60 -w '%{http_code}' -X "$1"
    --aws-sigv4 "aws:amz:kr-standard:s3")
  if [ "${method}" = GET ]; then
    args+=(-o "${file}")
  else
    args+=(-o /dev/null -H 'Content-Type: application/json' --data-binary "@${file}")
  fi
  printf 'user = "%s:%s"\n' "${NCP_ACCESS_KEY}" "${NCP_SECRET_KEY}" \
    | curl -K - "${args[@]}" "${endpoint}/${DEPLOY_BUCKET}/${key}" || true
}

request_file="$(mktemp)"
status_file="$(mktemp)"
trap 'rm -f "${request_file}" "${status_file}"' EXIT

jq -n --arg request_id "${request_id}" --arg service "${service}" --arg image "${image}" \
  --arg action "${action}" --argjson params "${params}" \
  '{request_id: $request_id, service: $service, image: $image, action: $action, params: $params}' \
  > "${request_file}"
code="$(s3 PUT "deploy/${service}.json" "${request_file}")"
if [ "${code}" != 200 ]; then
  echo "::error::writing the deploy request failed with HTTP ${code}"
  exit 1
fi
echo "requested ${action} of ${image} (request ${request_id})"

deadline=$((SECONDS + wait_seconds))
last_state=""
while [ "${SECONDS}" -lt "${deadline}" ]; do
  sleep 15
  code="$(s3 GET "deploy/${service}.status.json" "${status_file}")"
  [ "${code}" = 200 ] || continue
  [ "$(jq -r '.request_id // ""' "${status_file}")" = "${request_id}" ] || continue
  state="$(jq -r '.state' "${status_file}")"
  if [ "${state}" != "${last_state}" ]; then
    echo "agent on $(jq -r '.host' "${status_file}"): ${state}"
    last_state="${state}"
  fi
  case "${state}" in
    succeeded|failed)
      echo "--- deploy log (last lines) ---"
      jq -r '.log_tail[]' "${status_file}"
      [ "${state}" = succeeded ] && exit 0
      echo "::error::deploy failed on the VM"
      exit 1
      ;;
  esac
done
echo "::error::no result from the VM agent within ${wait_seconds}s. Check that the VM is running and its timer is active."
exit 1
