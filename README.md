# MediaPipe to Mixamo (MP2MM)

MediaPipe로 영상의 자세와 손가락을 추적하고 모델용 애니메이션 JSON을 생성하는 Python 도구입니다.

## 실행

Windows에서 Python 3.13을 설치하고 프로젝트 폴더에서 `build.bat`을 실행하세요. 생성된 `dist/mp2mm/mp2mm.exe`를 실행합니다. 패키징 없이 실행하려면 가상 환경에 `mp2mm-requirements.txt`를 설치한 뒤 `python src/main.py`를 실행하세요.

입력 모델은 Pixel3D에서 내보낸 바인딩 포즈 JSON입니다. PNG, GIF, 동영상 또는 YouTube URL을 선택하고 출력 JSON 위치를 지정하세요. YouTube 변환에는 패키지에 포함되는 Node.js 런타임과 인터넷 연결이 필요합니다.

웹캠 실시간 연결은 Pixel3D의 Live webcam에서 시작합니다. 이 모드는 Pixel3D가 내보낸 모델 JSON을 `--arg1`로 전달해 실행합니다. 녹화 제어는 연결된 MP2MM 창에서 수행합니다.

## 폴더

- `src/main.py` — GUI
- `src/helper/` — 자세 변환, 손 추적, 녹화
- `src/models/` — MediaPipe Tasks 모델
- `src/pyqt_gui/` — Qt UI
- `mp2mm_hooks/` — 패키징 훅
- `mp2mm.spec` — PyInstaller 설정

## Git

이 저장소의 `.gitattributes`는 Git 필터를 비활성화합니다. Tasks 모델은 일반 Git 파일로 저장됩니다. 각 모델은 GitHub의 100 MiB 단일 파일 제한보다 작습니다. 가상 환경과 빌드 결과는 `.gitignore`로 제외됩니다.
