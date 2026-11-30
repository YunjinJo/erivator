# erivator 계획

이미지를 올리면 AI 모델로 업스케일하는 프로그램. Synology 같은 NAS의 컨테이너, PC, 브라우저, 모바일 앱 등 여러 환경에서 쓸 수 있게 만든다.

## 설계 원칙

1. **모델은 ONNX 하나, 실행 방식만 환경마다 다르게.** ONNX Runtime 하나로 서버(CPU, NVIDIA GPU), 브라우저(WebGPU), Android, iOS(Core ML)를 모두 지원한다.
2. **API는 하나, 클라이언트는 여러 개.** 서버가 REST API를 제공하고 웹 UI, 모바일 앱, CLI가 모두 이 API를 쓴다.
3. **큰 이미지는 항상 조각(타일)으로 나눠 처리.** 각 조각을 주변 여백(context)과 함께 처리한 뒤 여백을 잘라 내고 이어 붙인다. 결과는 바로 8비트 출력 버퍼에 쓰므로 메모리를 출력 이미지 크기만큼만 쓴다.

## 지원할 환경

| 환경 | 처리하는 곳 | 구현 |
|---|---|---|
| Synology와 홈서버 (Docker) | 서버 CPU | FastAPI + ONNX Runtime(CPU) |
| NVIDIA GPU가 있는 PC | 서버 GPU | 같은 이미지의 CUDA 버전 |
| 브라우저 (PC, 모바일) | 서버 | 웹 UI(PWA). 홈 화면에 설치 가능 |
| Android, iOS 앱 | 서버 또는 기기 자체 | React Native + onnxruntime |
| 명령줄 | 로컬 | core 패키지의 CLI |

## 저장소 구성

```
erivator/
  core/     # Python: 모델 목록, 다운로드와 ONNX 변환, 전처리, 타일 처리, CLI
  server/   # FastAPI, 작업 큐, 웹 UI 파일 제공          (Phase 2)
  web/      # React + Vite + TypeScript (PWA)           (Phase 3)
  mobile/   # React Native (Expo)                       (Phase 4)
  deploy/   # Dockerfile, docker-compose.yml, Synology 안내 (Phase 2)
  docs/
```

모델 목록(이름, 원본 주소, SHA-256, 구조)은 `core` 패키지 안에 코드로 둔다. 모델 파일은 git에 넣지 않고 사용자 캐시 폴더(`~/.cache/erivator/models`, 환경변수 `ERIVATOR_MODELS_DIR`로 변경 가능)에 받는다.

## 모델 (Real-ESRGAN, BSD-3-Clause)

| 이름 | 원본 파일 | 용도 |
|---|---|---|
| `general-x4` | realesr-general-x4v3 | 기본값. 작고 빠름. 일반 사진. NAS CPU와 모바일용 |
| `photo-x4` | RealESRGAN_x4plus | 품질이 더 높지만 무거움. GPU 환경용 |
| `photo-x2` | RealESRGAN_x2plus | 2배 확대 전용 |
| `anime-x4` | RealESRGAN_x4plus_anime_6B | 일러스트, 애니메이션 |

배포 전에 각 모델 파일의 라이선스를 다시 확인한다.

## 단계별 계획

### Phase 0 — 기반
- 폴더 구조, Python 3.12 + uv 워크스페이스, ruff, pytest, GitHub Actions CI.
- 완료 기준: CI 통과.

### Phase 1 — 코어 + CLI
- PyTorch 가중치를 받아 ONNX로 바꾸는 명령(`erivator models fetch`). 입력 크기는 자유. PyTorch는 변환할 때만 필요한 선택 의존성.
- 전처리: 사진 회전 정보(EXIF) 반영, 투명 배경은 따로 확대, 흑백·16비트·CMYK 이미지를 RGB로 변환, ICC 색 프로필 유지.
- 타일 처리, 모델 배율과 다른 최종 배율(예: 4배 모델로 3배), PNG/JPEG/WebP 출력, 출력 픽셀 수 상한.
- 명령: `erivator upscale in.jpg -o out.png --model general-x4`, `erivator models list`, `erivator bench`.
- 완료 기준: 조각으로 나눠 처리한 결과와 한 번에 처리한 결과가 허용 범위 안에서 같음. 성능 측정 명령 포함.
- 결과(2026-11-30): 네 모델 모두 변환했고, 각 모델의 ONNX 결과가 PyTorch 결과와 같은지 확인했다. 타일 여백은 모델마다 필요한 크기가 달라서, 측정한 값을 모델별 기본값으로 정해 ONNX 파일에 함께 저장했다. 아래 표는 조각 처리 결과와 한 번에 처리한 결과의 차이(0–255 단계)다.

  | 모델 | 여백 16 | 여백 32 | 여백 48 | 여백 64 | 여백 96 | 기본값 |
  |---|---|---|---|---|---|---|
  | general-x4 | 평균 0.04 / 최대 4 | 0.00 / 1 | 0 / 0 | | | 16 |
  | photo-x4 | 0.66 / 31 | 0.16 / 8 | 0.03 / 4 | | | 48 |
  | anime-x4 | 0.15 / 23 | 0.01 / 2 | 0.00 / 1 | | | 48 |
  | photo-x2 | 1.13 / 34 | 0.76 / 25 | 0.36 / 17 | 0.16 / 11 | 0.04 / 2 | 96 |

  photo-x2는 해상도를 절반으로 접어서 처리하기 때문에 입력 기준으로 두 배 먼 곳까지 영향을 받는다. 그래서 여백이 가장 많이 필요하다.

### Phase 2 — 서버 + Docker (Synology)
- API: `POST /api/jobs`(업로드), `GET /api/jobs/{id}`(진행 상황), `GET /api/jobs/{id}/result`(결과), `GET /api/models`(모델 목록).
- 작업 큐는 프로세스 안의 워커와 SQLite. Redis 불필요.
- 환경변수로 제한: 입력·출력 최대 픽셀 수, 동시 작업 수, CPU 스레드 수. 결과 파일 자동 삭제. 선택적 API 키 인증.
- Docker 이미지는 amd64와 arm64를 모두 빌드해 GHCR에 올린다. 모델 변환은 빌드 단계에서 하고 실행 이미지에는 PyTorch를 넣지 않는다.
- `docker-compose.yml`은 Container Manager의 "프로젝트"에 그대로 등록할 수 있게 만든다.
- 완료 기준: NAS에서 compose로 실행, 업로드한 이미지의 결과를 내려받을 수 있음. 처리 시간을 실제로 재서 기본 모델 확정.
- 결과(2026-11-30): 서버(`server/`), Dockerfile, compose, Synology 안내([SYNOLOGY.md](SYNOLOGY.md))를 만들었다. 결정한 것:
  - 작업 목록 API는 두지 않는다. 작업 ID(무작위 128비트)를 아는 사람만 결과를 받을 수 있어서, API 키가 없어도 같은 네트워크의 다른 사람이 결과를 볼 수 없다.
  - 업로드 때는 헤더만 읽어 크기를 확인한다(PNG의 EXIF 회전 정보를 읽으면 이미지 전체를 디코딩하게 되므로 피한다). 디코딩은 작업을 처리할 때 한 번만 한다.
  - 처리 중에 재시작되면 그 작업은 대기열로 돌아간다. 정상 종료는 현재 타일까지 기다린다. 프로세스가 갑자기 죽은 경우만 시도 횟수로 세고, 3번이면 실패로 처리한다. 메모리가 4GB인 NAS에서 한 이미지 때문에 재시작이 끝없이 반복되는 일을 막기 위해서다. 취소는 다음 타일이 끝날 때 멈춘다.
  - 결과 메모리(2026-11-30 측정, 모델 메모리 제외, 200MP 결과 기준): 엔진이 조각을 Pillow 이미지에 바로 붙이고, JPEG용 흰 배경 합성을 그 자리에서 하도록 바꿨다. 그 결과 RGB는 1.37GB에서 0.93GB(MP당 4.7MB), 투명→PNG는 1.65GB에서 1.08GB(5.4MB), 투명→JPEG는 2.45GB에서 1.22GB(6.1MB)로 줄었다. 큰 모델(약 1.6GB)과 합쳐 3GB 컨테이너에 들어가도록 compose 기본 상한을 150MP로 정했다.
  - 남은 개선: 4배 모델로 2배 결과를 만들 때도 먼저 4배 크기를 다 만든다. 조각마다 줄여서 붙이면 12MP 사진의 2배 결과도 150MP 상한 안에서 만들 수 있다.
  - 업로드 크기는 본문을 받는 동안 센다. `Content-Length`가 없는 청크 업로드도 상한을 넘는 순간 끊는다. 대기열 상한은 업로드를 검사하는 동안 미리 자리를 잡아 두는 방식이라, 동시에 여러 업로드가 들어와도 넘지 않는다.
  - 이미지는 uid 1000으로 실행하고 데이터는 named volume에 둔다. Synology 공유 폴더 권한 문제를 피하기 위해서다.
  - 남은 것: 개발 PC에 Docker가 없어서, Docker 이미지는 PR CI(`smoke-test` 작업)에서 빌드하고 실행해 확인한다. 실제 NAS에서 실행하고 속도를 재는 일은 NAS 모델을 알고 나서 한다.

### Phase 3 — 웹 UI (PWA)
- 드래그 앤 드롭 업로드, 모델·배율 선택, 진행률, 원본·결과 비교 슬라이더, 다운로드.
- 서버가 웹 UI도 함께 제공해 컨테이너 하나로 끝낸다. 이 단계부터 휴대폰 브라우저에서도 쓸 수 있다.

### Phase 4 — 모바일 앱
- 4a 서버 모드: NAS 주소 등록, 사진 앱 공유 메뉴에서 바로 업로드, 결과를 갤러리에 저장.
- 4b 기기 자체 처리 모드: 작은 모델을 휴대폰 하드웨어 가속으로 실행. 메모리와 발열 때문에 조각을 작게 나눈다.

### Phase 5 — 확장 (선택)
- NVIDIA GPU용 CUDA 이미지, 브라우저 안에서 처리하는 모드(WebGPU), 여러 장 일괄 처리, 얼굴 복원(라이선스 확인 필요).

## 미리 알아둘 제약

- NAS에는 보통 GPU가 없어 CPU로 처리한다. 큰 모델은 한 장에 몇 분이 걸릴 수 있어 작은 모델을 기본으로 쓴다.
- 결과 이미지가 아주 커진다. 4000×3000을 4배로 키우면 16000×12000(약 1.9억 픽셀), 메모리 약 576MB. 입력·출력 픽셀 수 상한이 필요하다.
- iOS 앱은 빌드에 macOS(또는 클라우드 빌드)와 유료 Apple Developer 계정이 필요하다. Android는 APK로 바로 설치할 수 있다.
- 외부에 공개하면 인증과 HTTPS가 필요하다. DSM 역방향 프록시나 Tailscale로 처리한다.

## 정해야 할 것

1. ~~NAS 모델명 (CPU와 RAM)~~ → Synology DS925+ (AMD Ryzen V1500B 4코어/8스레드, 4GB). compose 기본값을 여기에 맞췄다(`mem_limit: 3g`, 동시 처리 1).
2. 주로 올릴 이미지 종류: 사진인지, 일러스트·애니메이션인지
3. iOS도 필요한지, Android만 필요한지
4. 집 밖에서도 접속할지
5. 모바일 프레임워크: React Native(추천, 웹과 TypeScript 공유) 또는 Flutter
