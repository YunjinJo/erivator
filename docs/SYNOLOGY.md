# Synology NAS에서 실행하기

Container Manager로 erivator 서버를 띄우는 방법입니다. DSM 버전에 따라 메뉴 이름이 조금 다를 수 있습니다.

## 1. 확인할 것

- **DSM 7.2 이상**과 **Container Manager** 패키지(패키지 센터에서 설치)
- **CPU**: 이미지는 `amd64`(Intel/AMD, 대부분의 Plus 모델)와 `arm64`용이 있습니다. 제어판 → 정보 센터에서 CPU를 확인하세요. Container Manager를 지원하지 않는 모델에서는 실행할 수 없습니다.
- **메모리**: 기본 모델 `general-x4`는 약 0.5GB, 큰 모델(`photo-x4`, `photo-x2`, `anime-x4`)은 약 1.6GB가 필요합니다. 결과 이미지를 담는 메모리는 이와 별도로 MP당 약 5~6MB가 듭니다(결과 150MP면 약 0.9GB). 메모리가 2GB인 NAS라면 `general-x4`만 켜 두세요(아래 `ERIVATOR_ENABLED_MODELS`).

### DS925+ 기준 설정

DS925+는 AMD Ryzen V1500B(4코어/8스레드, 2.2GHz)와 4GB 메모리(최대 32GB)를 씁니다. `amd64` 이미지가 쓰입니다. 저장소의 `docker-compose.yml` 기본값은 이 모델에 맞춰 두었습니다.

- `mem_limit: 3g`와 `ERIVATOR_MAX_OUTPUT_MP: "150"`: 가장 큰 모델로 150MP 결과를 만들어도 약 2.5GB 안에 들어가고, DSM이 쓸 1GB 정도가 남습니다. `general-x4`만 쓴다면 200MP까지 괜찮습니다. 메모리를 늘렸다면 두 값을 함께 올리세요.
- 결과 픽셀 수는 모델이 만든 크기 기준입니다. 4배 모델은 `scale`을 2로 줘도 먼저 4배로 만든 뒤 줄이므로, 12MP 사진(4배면 192MP)은 150MP 상한에 걸립니다. 그럴 때는 2배 모델 `photo-x2`를 쓰거나, 상한을 올려야 합니다.
- `ERIVATOR_WORKERS: "1"`: 한 번에 한 장만 처리합니다. 4GB에서는 두 장을 동시에 처리하면 메모리가 모자랍니다.
- `ERIVATOR_THREADS: "0"`: ONNX Runtime이 물리 코어 4개를 씁니다. 하이퍼스레드는 DSM과 다른 서비스 몫으로 남습니다.
- 처리 속도는 아직 DS925+에서 재 보지 않았습니다. 비슷한 급인 Intel N100(4코어)에서는 1MP 사진 한 장에 `general-x4`로 약 34초, `photo-x4`로 약 14분이 걸렸습니다. 설치한 뒤 아래 "NAS에서 속도 재기"로 확인해 주세요.

## 2. 프로젝트 만들기

1. File Station에서 `docker/erivator` 폴더를 만듭니다.
2. Container Manager → **프로젝트** → **생성**을 누릅니다.
3. 프로젝트 이름은 `erivator`, 경로는 위에서 만든 폴더로 정합니다. 원본은 **docker-compose.yml 만들기**를 고릅니다.
4. 저장소의 [`deploy/docker-compose.yml`](../deploy/docker-compose.yml) 내용을 붙여 넣습니다.
5. 필요하면 `environment` 값을 바꿉니다(아래 표 참고). 집 밖에서 접속할 계획이라면 `ERIVATOR_API_KEY`에 길고 무작위한 값을 꼭 넣으세요.
6. 마법사를 끝내면 이미지(`ghcr.io/yunjinjo/erivator:latest`)를 받아 컨테이너를 시작합니다.

> 이미지는 `main` 브랜치에 병합될 때 GitHub Actions가 GHCR에 올립니다. GHCR 패키지는 처음에 비공개로 만들어집니다. NAS에서 로그인 없이 받으려면 GitHub의 패키지 설정에서 공개로 바꾸거나, NAS에서 `docker login ghcr.io`로 로그인해야 합니다.

## 3. 써 보기

브라우저에서 `http://<NAS 주소>:8080/docs`를 엽니다.

1. `POST /api/jobs` → **Try it out** → `file`에 이미지를 고르고 **Execute**를 누릅니다. 응답에 작업 `id`가 나옵니다.
2. `GET /api/jobs/{job_id}`에 그 `id`를 넣어 실행하면 진행률(`progress`)이 보입니다. `status`가 `done`이 될 때까지 다시 실행합니다.
3. `GET /api/jobs/{job_id}/result`를 실행하면 결과 이미지를 내려받을 수 있습니다.

API 키를 설정했다면 화면 위쪽의 **Authorize**에 키를 먼저 넣으세요.

## 4. NAS에서 속도 재기

SSH로 접속할 수 있다면 다음 명령으로 이 NAS에서의 속도를 잴 수 있습니다.

```sh
sudo docker exec erivator erivator bench --size 512
sudo docker exec erivator erivator bench --size 512 -m anime-x4 --runs 1
```

`speed` 값(입력 MP/s)으로 처리 시간을 가늠할 수 있습니다. 예를 들어 0.03이면 1MP 사진 한 장에 약 33초가 걸립니다.

## 설정

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `ERIVATOR_API_KEY` | 없음 | 설정하면 모든 `/api` 요청에 `X-API-Key` 헤더가 필요합니다(`/api/health` 제외) |
| `ERIVATOR_WORKERS` | 1 | 동시에 처리할 이미지 수. 이미지마다 모델 메모리가 따로 필요합니다 |
| `ERIVATOR_THREADS` | 0 | 이미지 하나에 쓸 CPU 스레드 수. 0은 전부 |
| `ERIVATOR_ENABLED_MODELS` | 전부 | 쉼표로 구분한 모델 목록. 예: `general-x4,anime-x4` |
| `ERIVATOR_DEFAULT_MODEL` | `general-x4` | 요청에 모델이 없을 때 쓰는 모델 |
| `ERIVATOR_MAX_UPLOAD_MB` | 50 | 업로드 파일 크기 상한 |
| `ERIVATOR_MAX_INPUT_MP` | 50 | 입력 이미지 픽셀 수 상한(메가픽셀) |
| `ERIVATOR_MAX_OUTPUT_MP` | 200 (compose는 150) | 결과 이미지 픽셀 수 상한(메가픽셀). 모델이 만든 크기 기준 |
| `ERIVATOR_MAX_QUEUE` | 20 | 대기 중이거나 처리 중인 작업 수 상한. 넘으면 429 |
| `ERIVATOR_RESULT_TTL_HOURS` | 24 | 끝난 작업과 결과 파일을 지우기까지의 시간 |
| `ERIVATOR_PORT` | 8080 | 컨테이너 안에서 서버가 듣는 포트 |

## 집 밖에서 접속하기

- 먼저 `ERIVATOR_API_KEY`를 설정하세요. 키가 없으면 주소를 아는 누구나 NAS CPU를 쓸 수 있습니다.
- **역방향 프록시**: 제어판 → 로그인 포털 → 고급 → 역방향 프록시에서 `https://upscale.내도메인` → `http://localhost:8080`을 추가하고, Let's Encrypt 인증서를 붙입니다. 업로드가 큰 경우를 위해 프록시의 요청 크기 제한도 확인하세요.
- **Tailscale**: 포트를 열지 않고 내 기기에서만 접속하려면 Synology용 Tailscale 패키지가 더 간단합니다.

## 업데이트와 데이터

- **업데이트**: 프로젝트를 중지한 뒤 이미지를 다시 받아(**작업 → 빌드** 또는 이미지 메뉴에서 업데이트) 다시 시작합니다.
- **데이터**: 작업 기록과 결과는 `erivator-data` 볼륨에 저장되고, 설정한 시간이 지나면 지워집니다.
- **재시작**: 컨테이너를 멈추면 지금 처리 중인 타일이 끝날 때까지 기다린 뒤, 그 작업을 대기열로 돌려놓습니다. 다시 시작하면 처음부터 다시 처리합니다. 메모리 부족 등으로 컨테이너가 갑자기 죽으면 그 작업은 다시 시도되지만, 3번 연달아 죽게 만든 작업은 실패로 처리합니다. 그래서 컨테이너가 계속 재시작되는 일은 없습니다.
- **공유 폴더에 저장하고 싶을 때**: `volumes`를 `- /volume1/docker/erivator/data:/data`처럼 바꾸면 됩니다. 다만 컨테이너가 uid 1000으로 실행되므로, 그 폴더에 쓰기 권한이 필요합니다. 쓸 수 없다면 `user: "<NAS 사용자 uid>:<gid>"`를 서비스에 추가하세요. SSH에서 `id` 명령으로 uid와 gid를 확인할 수 있습니다.
