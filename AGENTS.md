# AGENTS.md

이 저장소에서 일하는 AI 에이전트(Claude Code, agy 등)가 따르는 규칙이다. Claude Code는 `CLAUDE.md`를 거쳐 이 파일을 읽는다.

## 먼저 읽을 문서

1. `doc/INDEX.md`: 문서 목록과 상태
2. `doc/STATUS.md`: `develop`·운영 반영 상태, 다음 할 일, 주의사항
3. 작업할 항목의 계획서 (`INDEX.md`에서 찾는다)
4. 필요할 때: 미완료 항목과 우선순위는 `doc/ROADMAP.md`, 지난 배치 기록은 `doc/HISTORY.md`

`doc/`는 git에서 제외된 로컬 전용 폴더다. 최상위 4개(`INDEX.md`·`STATUS.md`·`ROADMAP.md`·`HISTORY.md`)는 늘 현재 상태이고, 하위 폴더(`plans/`·`analysis/`·`tests/`)의 문서는 작성 시점의 기록이다.

- 워크트리에는 `doc/`가 없다. `git worktree list` 첫 줄(원래 저장소)의 `doc/`를 읽고, 세션을 띄울 때 `--add-dir`로 붙인다.
- 검색 도구가 `.gitignore` 대상을 건너뛸 수 있다. 문서 검색은 `grep -r` 또는 `rg --no-ignore`로 한다.
- 문서가 현재 사실인지는 `INDEX.md` 또는 문서 맨 위 머리말의 `status`로 판단한다. `done` 계획서는 맨 위 "결과" 절이 실제 구현이고, 본문은 계획 시점의 글이라 코드와 다를 수 있다.

## 브랜치·커밋

- 로드맵 항목마다 `develop`에서 `feat/<항목>-<주제>` 브랜치를 만든다 (예: `feat/i1-2-3-recency-mmr`).
- `develop`에는 `--no-ff`로 머지하고 메시지는 `merge(<범위>): <브랜치> 브랜치를 develop으로 머지`로 쓴다.
- 커밋 메시지는 한국어 Conventional Commits다 (`feat(rag): …`, `fix(sync): …`, `chore(git): …`).
- 머지·push·PR은 사용자가 확인한 뒤에만 한다. `main` push는 Cloud Build 배포를 일으킨다 (`backend/**` → API, `frontend/**`·`firebase.json` → Hosting).

## 테스트·린트

백엔드는 `backend/`에서 돌린다.

```bash
export GEMINI_FALLBACK_CONFIG_PATH=   # 실제 Gemini 호출 차단 (아래 주의 참고)
../.venv/bin/pytest -q
ruff check --no-cache --select E,F,I,W --ignore E501 --line-length 120 --target-version py314 --config lint.isort.length-sort=true .
```

ruff는 CI와 같은 옵션으로 돌린다. 옵션 없이 돌리면 `E501`이 걸린다. import는 길이순으로 정렬한다(`ruff.toml`의 `length-sort`). 고칠 때는 같은 명령에 `--fix`를 붙인다.

프론트엔드는 `frontend/`에서 `npm test`(vitest)와 `npm run build`(`tsc --noEmit && vite build`)를 돌린다.

## 주의

- 실제 Gemini 호출: `GEMINI_API_KEY`가 없으면 `backend/app/config.py`가 연계 프로젝트 설정 파일의 키로 폴백해 실제(유료) API를 호출한다. 호출하면 안 되는 실행에서는 `GEMINI_FALLBACK_CONFIG_PATH=`(빈 값)을 export하고, 검증 스크립트에는 가짜 임베더를 주입한다. 실제 호출이 필요하면 호출 종류와 횟수를 먼저 사용자에게 알리고 승인을 받는다. 키는 출력하지 않는다.
- 로컬 DB `data/news_search.db`는 검증 중 읽기 전용으로 다룬다. 쓰기가 필요한 실험은 사본을 만들어 `DB_PATH`로 지정한다.
- 운영 서비스 환경 변수 변경, 운영 API 호출(`POST /api/v1/sync` 등), GCS 스냅샷 업로드는 사용자 승인 후에만 한다.

## 문서 규칙

- 위치·파일명: `doc/plans/DEV_PLAN_<항목>_<주제>_<YYYYMMDD>.md`, `doc/analysis/ANALYSIS_…`, `doc/tests/TEST_…` (테스트 출력 원문은 `doc/tests/raw/`)
- 머리말: 맨 위 YAML에 `item`(목록), `type`(`plan`·`analysis`·`test`), `status`(`planned`·`in-progress`·`done`·`superseded`·`historical`), `date`, `branch`, `commits`를 둔다. 제목 아래에는 `대상 브랜치:`, `관련 코드:` 줄을 둔다.
- 다른 문서는 `doc/<폴더>/<파일명>` 경로와 항목 ID(`I1-1`)로 가리키고, 바뀌는 절 번호(`§5.5`)에 기대지 않는다.
- 새 문서는 `doc/INDEX.md`에 한 줄 등록한다. `.gitignore`는 고치지 않는다 (`doc/` 전체가 제외되어 있다).
- 항목을 머지하면 계획서 머리말의 `status`·`commits`와 맨 위 "결과" 절(구현, 계획과 달라진 점, 검증 수치, 남은 일)을 채우고, `doc/ROADMAP.md`에서 그 항목을 완료 표 한 줄로 옮기고, `doc/HISTORY.md` 끝에 배치 기록을 더하고, `doc/INDEX.md`를 갱신하고, `doc/STATUS.md`를 덮어쓴다.
- 이 파일과 `CLAUDE.md`는 git으로 추적한다. 홈 경로, 버킷 이름, 키 같은 환경 정보는 쓰지 않는다.
