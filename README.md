# erivator

AI 모델(Real-ESRGAN)로 이미지를 업스케일하는 프로그램입니다. NAS 컨테이너, PC, 브라우저, 모바일 앱 등 여러 환경에서 쓰는 것이 목표입니다. 전체 계획은 [docs/PLAN.md](docs/PLAN.md)에 있습니다.

현재 단계: **Phase 1 — 코어 + CLI**. 서버, 웹 UI, 모바일 앱은 아직 없습니다.

## 준비

- [uv](https://docs.astral.sh/uv/)
- Windows에서는 [Microsoft Visual C++ 재배포 패키지(x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)가 필요합니다. ONNX Runtime과 PyTorch가 이 패키지를 씁니다.

```sh
uv sync
```

## 모델 받기

모델은 git에 들어 있지 않습니다. 원본 PyTorch 가중치를 받아 체크섬을 확인한 뒤 ONNX로 변환합니다.

```sh
uv run erivator models fetch general-x4   # 기본 모델 하나
uv run erivator models fetch all          # 전부
uv run erivator models list
```

| 이름 | 배율 | 용도 | 기본 타일 / 여백 | 1MP 처리 시간* | 최대 메모리* |
|---|---|---|---|---|---|
| `general-x4` (기본) | 4배 | 일반 사진. 작고 빠름 | 512 / 16 | 약 34초 | 약 0.5GB |
| `photo-x4` | 4배 | 사진, 품질 높음. 아주 느림 | 256 / 48 | 약 14분 | 약 1.6GB |
| `photo-x2` | 2배 | 사진 2배 확대. 느림 | 512 / 96 | 약 4분 | 약 1.6GB |
| `anime-x4` | 4배 | 일러스트, 애니메이션 | 256 / 48 | 약 4분 | 약 1.6GB |

\* Intel N100(4코어) CPU에서 잰 값입니다. 저전력 NAS CPU와 비슷한 급입니다. 메모리에는 결과 이미지 자체(4배 확대한 12MP 사진이면 약 576MB)가 포함되지 않습니다. 타일을 줄이면 메모리가 줄고 속도는 조금 느려집니다.

모델 폴더는 Windows에서 `%LOCALAPPDATA%\erivator\models`, Linux와 macOS에서 `~/.cache/erivator/models`입니다. 환경변수 `ERIVATOR_MODELS_DIR`나 `--models-dir`로 바꿀 수 있습니다. 변환에는 PyTorch가 필요하지만(`uv sync`가 설치), 변환이 끝난 모델을 쓸 때는 필요 없습니다.

## 사용

```sh
uv run erivator upscale photo.jpg                     # photo_x4.jpg 생성
uv run erivator upscale photo.jpg -o big.png -s 2     # 4배 모델로 처리 후 2배 크기로 저장
uv run erivator upscale a.png b.png -o out/ -m anime-x4
uv run erivator bench -m general-x4 --size 512        # 속도 측정
```

| 옵션 | 설명 |
|---|---|
| `-o`, `--output` | 출력 파일. 여러 장이면 폴더. 없으면 입력 옆에 `<이름>_x4.<확장자>` |
| `-m`, `--model` | 모델 이름 또는 `.onnx` 파일 경로 |
| `-s`, `--scale` | 최종 배율. 모델 배율과 다르면 결과를 Lanczos로 다시 줄이거나 늘림 |
| `-f`, `--format` | `png`, `jpeg`, `webp`. 없으면 파일 이름으로 판단 |
| `-q`, `--quality` | JPEG/WebP 품질 (기본 95) |
| `--tile`, `--tile-pad` | 타일 크기와 타일 주변 여백(입력 픽셀). 없으면 모델 기본값. `--tile 0`은 한 번에 처리 |
| `--threads` | CPU 스레드 수 |
| `--device` | `cpu`(기본), `auto`, `cuda`, `dml`, `coreml`. CPU 외에는 해당 ONNX Runtime 빌드가 필요 |
| `--max-output-mp` | 결과가 이 메가픽셀보다 크면 거부 (기본 200, 0은 제한 없음) |

## 처리 방식

- **타일 처리**: 큰 이미지는 조각으로 나눕니다. 각 조각을 주변 여백과 함께 처리한 뒤 여백을 잘라 내고 출력 버퍼에 바로 씁니다. 메모리는 출력 이미지 크기 정도만 씁니다.
- **여백 기본값**: 모델마다 실제로 측정해 정했습니다. 조각으로 나눠 처리한 결과와 한 번에 처리한 결과를 비교해, 이음매가 보이지 않을 만큼 차이가 작아지는 값입니다. 모델 파일 안에 함께 저장됩니다.
- **입력**: 사진 회전 정보(EXIF)를 반영합니다. 투명 배경은 따로 Lanczos로 확대합니다. 흑백은 흑백으로 저장하고, 16비트 흑백 입력은 16비트 정밀도로 처리합니다. CMYK 등은 RGB로 바꿉니다. 애니메이션 이미지는 첫 프레임만 씁니다.
- **출력**: ICC 색 프로필은 유지합니다. EXIF(카메라 정보, GPS 위치)는 복사하지 않습니다. JPEG는 투명을 지원하지 않아 흰 배경 위에 합칩니다. WebP는 한 변이 16383픽셀을 넘을 수 없습니다.

## 개발

```sh
uv run pytest
uv run ruff check
uv run ruff format
```

`core/tests/test_real_models.py`는 실제 모델이 설치되어 있을 때만 돌아갑니다. CI(GitHub Actions)는 Ubuntu와 Windows에서 린트와 테스트를 실행합니다.

## 라이선스

코드는 [MIT](LICENSE)입니다. 모델 가중치는 [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)(BSD-3-Clause)의 것입니다.
