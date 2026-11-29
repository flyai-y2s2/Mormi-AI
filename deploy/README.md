# NCP 배포

`develop` push → GitHub Actions가 Lint & Test → 이미지를 NCP Container Registry(NCR)에 push → 배포 버킷에 요청 작성 → NCP AI VM의 배포 에이전트가 요청을 가져가 이미지 안의 [`ncp-deploy.sh`](ncp-deploy.sh) 실행 → 결과를 Actions에 표시.

AI VM은 Private 서브넷에 있어 SSH로 들어가지 않는다. 에이전트, 배포 버킷, VM 구성은 [Mormi-INFRA `deploy/`](https://github.com/flyai-y2s2/Mormi-INFRA/tree/main/deploy)가 관리한다. 배포 절차는 예전 EC2 SSH 스크립트를 옮긴 것이며 마이그레이션 단계 선택, stable copy prewarm, 모델 smoke, prompt cache smoke, 후보 컨테이너 검증, 롤백, ladder worker 교체 순서는 같다.

## 실행 방법

| 상황 | 방법 | 요청 |
| --- | --- | --- |
| 일반 배포 | `develop` push | `action=deploy` |
| canary 조정 배포 | Actions → `Run workflow` → `deploy` + canary 비율 | `action=deploy`, `params.canary` |
| 긴급 V2 차단 | Actions → `Run workflow` → `disable-v2` | `action=disable-v2`, 이미지 없음 |

긴급 차단은 이미지를 빌드하지 않는다. 에이전트가 마지막으로 배포에 성공한 이미지의 스크립트로 현재 이미지를 canary 0으로 다시 띄운다.

## 환경변수 파일

배포 버킷의 `secrets/ai.env`에 둔다. 에이전트가 요청마다 VM의 `/etc/mormi-ai/mormi.env`로 덮어쓴다. 예전 EC2의 `mormi.env` 내용을 그대로 옮기되 다음을 바꾼다.

| 키 | 값 |
| --- | --- |
| `MORMI_DATABASE_URL` | Cloud DB for PostgreSQL의 `mormi_ai` 데이터베이스와 `mormi_ai` 사용자 |
| `MORMI_OBSERVATION_INGEST_URL` | `https://iamsam.kr/api/be/internal/v1/observations/events` |
| `MORMI_OBSERVATION_INGEST_KEY` | BE `MORMI_OBSERVATION_INGEST_KEY`와 같은 값 |
| `MORMI_PILOT_WITHOUT_CLAUDE` | 파일럿의 DB·Ladder 모델·API 연결만 검증할 때 `true` |

예전에는 GitHub Secret과 Vercel 주소로 위 두 값을 배포 때 써 넣었다. 지금은 파일에 직접 두며, 비어 있으면 아무것도 바꾸지 않고 실패한다.

`MORMI_PILOT_WITHOUT_CLAUDE=true`이면 Claude 키를 컨테이너에 넘기지 않고 Claude를 호출하는 사전 검증을 건너뛴다. PostgreSQL 마이그레이션, Ladder 모델 검증, 후보 컨테이너 상태 확인은 실행한다. API 상태는 `llm_configured=false`를 반환하고 새 V2 배정은 0%로 유지된다. Claude를 쓰는 대화 기능을 검증하려면 이 값을 제거하고 사용 가능한 Claude 키로 배포한다.

## 유지되는 설정

에이전트가 `mormi.env`를 매번 덮어쓰므로 배포 사이에 유지해야 하는 값은 `/etc/mormi-ai/overrides.env`에 저장한다. 컨테이너는 `mormi.env` 위에 `overrides.env`를 덮은 `runtime.env`를 읽는다.

| 키 | 저장 시점 |
| --- | --- |
| `MORMI_DIALOGUE_V2_CANARY_PERCENT` | 긴급 차단(0), canary 조정 배포, transition 단계 배포(0) |
| `MORMI_RUNTIME_CONTRACT_VERSION`, `MORMI_PROMPT_CACHING_ENABLED`, `MORMI_PROMPT_CACHE_TTL`, `MORMI_PROMPT_CACHE_STAGES` | 후보가 모든 검증을 통과한 뒤 |
| `MORMI_STAR_NOTE_EVENTS_ENABLED` | 후보가 모든 검증을 통과한 뒤 |

그래서 긴급 차단 뒤의 일반 배포도 canary 0을 유지한다. 다시 열려면 canary 조정 배포로 비율을 고른다.

## Ladder 모델

배포 스크립트는 모델 버킷 `mormi-pilot-models`에서 모델을 받아 `/opt/mormi/models/ladder-v2`에 둔다.

```sh
tar -czf ladder-v2.tar.gz -C <models 폴더> ladder-v2   # ladder-v2/model-manifest.json, ladder-v2/model/
shasum -a 256 ladder-v2.tar.gz > ladder-v2.tar.gz.sha256
```

두 파일을 NCP 콘솔에서 모델 버킷 최상위에 올린다. 체크섬이 VM의 마지막 값과 다를 때만 내려받고, 체크섬 확인과 새 이미지의 `check_ladder_runtime.py`를 통과한 뒤에 교체한다. 실패하면 기존 모델을 유지하고 배포를 멈춘다. 버킷에 체크섬 파일이 없으면 VM에 있는 모델을 그대로 쓴다.

## GitHub 설정

| 종류 | 이름 | 값 |
| --- | --- | --- |
| Secret | `NCP_CI_ACCESS_KEY`, `NCP_CI_SECRET_KEY` | CI 전용 Sub Account 키. NCR push와 배포 버킷 `deploy/*` 읽기·쓰기 |
| Variable(선택) | `NCR_REGISTRY` | 기본 `mormi-registry.kr.ncr.ntruss.com` |
| Variable(선택) | `DEPLOY_BUCKET` | 기본 `mormi-pilot-deploy` |

예전 값(`EC2_SSH_KEY`, `EC2_HOST`, `EC2_USER`, `MORMI_OBSERVATION_INGEST_KEY` Secret, AWS OIDC Role)은 쓰지 않는다.

## 확인

Actions의 요청 단계가 VM 결과와 배포 로그 마지막 40줄을 보여 준다. VM에서는 `journalctl -u mormi-deploy-agent`, `/var/log/mormi-deploy/ai-<request_id>.log`, `docker logs mormi-ai`, `docker logs mormi-ladder-worker`로 확인한다.
