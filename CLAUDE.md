# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 개요

Mormi-AI는 경계선지능 아동을 위한 "teachable agent" 수학 앱 모르미의 대화·교육 판단 서버입니다. 스택은 Python 3.12, FastAPI, LangGraph, Anthropic Claude, SQLAlchemy async, Alembic이고 기본 브랜치는 `develop`입니다. 문서, 주석, PR 본문은 대부분 한국어입니다.

```
브라우저 → Next.js 프록시 (Mormi-FE)
        → Spring BE (Mormi-BE, 학습자 인증·진행도·보상)
        → FastAPI Mormi-AI (X-Mormi-Service-Key, TurnContract 반환)
```

## 책임 경계 (이 저장소 쪽)

- **교육 판단은 모두 여기서 합니다.** 문제, 정답, 힌트, 도움카드, 시각자료, 사다리 상태(발화사다리 L, 힌트사다리 H), 완료 판정, 별노트 문장, 궁금해사전 카탈로그가 여기에 속합니다. LLM은 학습목표, 정답, 완료를 새로 만들지 않습니다. 결정형 LangGraph 엔진이 판단하고, Claude Sonnet이 아이 발화를 분류하며, Claude Haiku가 모르미 대사를 만듭니다.
- Spring BE는 `TurnContract`를 바꾸지 않고 FE에 그대로 전달합니다. AI가 생성한 문장은 믿지 않고 `completion.verified_facts`(와 `stage_completion_eligible` / `teach_reward_eligible`)만 사용합니다.
- 아이 발화 원문은 Spring DB에 저장되지 않고 AI로만 전달됩니다. AI가 동의 정책에 따라 암호화 저장하거나 폐기합니다.
- 별노트는 AI → Spring 방향의 멱등 outbox 이벤트(`star_note_created`, `event_id` / `note_id` 기준)로 전달됩니다. `MORMI_STAR_NOTE_EVENTS_ENABLED`로 켜고 끕니다.

## 명령

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'            # PostgreSQL은 ,postgres 추가. analysis/inference는 torch를 설치함
cp .env.example .env               # 설정은 모두 MORMI_ 접두사 (pydantic-settings, src/mormi_api/settings.py)
uvicorn mormi_api.main:app --reload   # Swagger는 :8000/docs, GET /health

ruff check src tests scripts       # CI와 같은 명령
mypy src scripts                   # strict 모드
pytest -q
pytest tests/test_engine.py::test_name -q   # 테스트 하나만 실행
python scripts/migrate_database.py          # Alembic 마이그레이션 (alembic/versions)
python scripts/export_openapi.py            # API 변경 후 docs/openapi.json 재생성
```

## 알아 둘 점

- `MORMI_ANTHROPIC_API_KEY`가 없어도 선택·조작 입력과 결정형 테스트는 돌아갑니다. 테스트는 LLM 대신 `FakeGateway`(`tests/conftest.py`)를 씁니다.
- **런타임 두 개가 함께 돌아갑니다.** `legacy-v1`은 `engine.py`와 `content.py`를 쓰고, `verdict-v1`(V2)은 `dialogue_v2_*` 모듈(`router`, `runtime`, `graph`, `ledger`, `speaker`, `*_content`)을 씁니다. 런타임은 **대화를 만들 때 한 번만** 고르고(대상 여부와 `MORMI_DIALOGUE_V2_CANARY_PERCENT` 기준) 저장합니다. 이후 턴, 조회, 재시도는 항상 저장된 엔진을 씁니다. 선택 기능인 세션 부모 그래프(`session_parent_*`)는 기본적으로 꺼져 있습니다.
- 콘텐츠는 생성물이 아니라 검수된 데이터입니다. `home_teaching_catalog.json`, `dialogue_v2_required_home_catalog.json`, `dictionary_catalog.json` / `dictionary_versions.json`, `*_content.py` 모듈이 여기에 해당합니다. 서버 시작과 테스트에서 계약 검증기가 돌아가며, 정답, 힌트 단계 H1~H3, 공개 사실, 사전 해시가 서로 어긋나면 서버 시작과 CI가 실패합니다. 사전 문구를 바꾸려면 `content_version`과 승인 기록을 함께 올려야 합니다.
- 대화 멱등 identity는 `(learner_id, learning_session_id, scene, scenario_id, conversation_round)`입니다. 네트워크 재시도는 같은 round를 쓰고, 명시적 재시작은 round를 올립니다.
- `src/mormi_api/ladder_model/`은 학습자별 사다리 시작 단계를 추천하는 선택형 ML 모델입니다. torch는 필요할 때만 불러옵니다.
- CI(`.github/workflows/deploy.yml`)는 `develop` 대상 PR에서 돌아갑니다. `develop`에 push하면 이미지를 NCP Container Registry(NCR)에 올리고 NCP VM의 배포 에이전트가 받아 배포합니다(`deploy/README.md`). 수동 `disable-v2` 비상 스위치가 있습니다.

## 계약을 바꿀 때

요청이나 응답 형태를 바꾸면 `python scripts/export_openapi.py`로 `docs/openapi.json`을 다시 만들고, `docs/API_SPEC.md`(시각자료는 `docs/VISUAL_CONTRACTS.md`)도 함께 고칩니다. 다른 저장소의 사용처도 확인하세요.
- Mormi-BE: `docs/API_LIST.md`, 그리고 BE 요청 본문을 이 저장소의 `SessionCreate` 스키마로 검증하는 `ParkDialogueAiContractTest`
- Mormi-FE: `docs/backend-contract.md`, 그리고 FE 쪽 턴 타입 `MormiTurn`이 있는 `mormi-web/app/mormi-dialogue.ts`
