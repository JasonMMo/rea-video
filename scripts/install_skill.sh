#!/usr/bin/env bash
# rea-video skill을 흔한 agent의 skills 디렉터리에 링크하고 CLI를 설치한다. 여러 번 실행해도 된다.
# PYTHON_BIN=python3.12 bash scripts/install_skill.sh   # 인터프리터 지정
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# ---- ffmpeg ----
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "⚠ ffmpeg / ffprobe을 찾을 수 없어 rea-video를 실행할 수 없습니다. 설치: macOS 'brew install ffmpeg', Ubuntu/Debian 'sudo apt install ffmpeg', Windows 'winget install Gyan.FFmpeg'" >&2
fi

# ---- Python >= 3.10 ----
# onnxruntime은 이미 출시된 Python 버전에만 사전 빌드 패키지를 제공한다. 너무 새로운 인터프리터(예: 막 출시된 3.15)에는 설치할 수 없다.
# 자동 선택 시 3.10–3.14를 우선하고, 없을 때만 더 새로운 버전으로 넘어간다.
py_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
py_known() { "$1" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 14)))' 2>/dev/null; }
CANDIDATES="python3 python3.14 python3.13 python3.12 python3.11 python3.10"
PY="${PYTHON_BIN:-}"
if [ -z "$PY" ]; then
  for c in $CANDIDATES; do
    if command -v "$c" >/dev/null 2>&1 && py_known "$c"; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  for c in $CANDIDATES; do
    if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then
      PY="$c"
      echo "⚠ $("$c" --version 2>&1)만 찾았습니다. onnxruntime이 이 버전의 설치 패키지를 아직 제공하지 않을 수 있습니다. 설치되지 않으면 3.12를 설치한 뒤 PYTHON_BIN=python3.12 bash $0 으로 실행하세요." >&2
      break
    fi
  done
fi
if [ -z "$PY" ] || ! py_ok "$PY"; then
  echo "✗ Python ≥ 3.10이 필요합니다(현재 ${PY:-python3}: $("${PY:-python3}" --version 2>&1 || echo 미설치))." >&2
  echo "  macOS: brew install python@3.12; Ubuntu: sudo apt install python3.12 python3.12-venv; Windows: winget install Python.Python.3.12; 그다음 PYTHON_BIN=python3.12 bash $0" >&2
  exit 1
fi
echo "사용할 인터프리터: ${PY}($("$PY" --version 2>&1))"
install_failed() {
  echo "✗ 설치에 실패했습니다. 위 출력을 확인하세요." >&2
  if ! py_known "$PY"; then
    echo "  $("$PY" --version 2>&1)은 너무 새로워 onnxruntime 등의 의존성이 아직 해당 설치 패키지를 제공하지 않을 수 있습니다. 3.10–3.14 인터프리터로 바꾸세요: PYTHON_BIN=python3.12 bash $0" >&2
  else
    echo "  다른 인터프리터로 다시 시도할 수 있습니다: PYTHON_BIN=python3.12 bash $0" >&2
  fi
  exit 1
}

# Python ≤ 3.12에서 OCR 의존성인 rapidocr-onnxruntime은 opencv-python을 함께 설치하며, 이는 rea-video의 opencv-python-headless와
# cv2 디렉터리를 공유하며, 나중에 설치된 것이 먼저 설치된 것을 덮어쓴다(3.13 이상에서 쓰는 rapidocr 3에는 없으므로 아래 과정은 자연스럽게 건너뛴다).
# headless 한 가지만 남긴다: opencv-python을 지운 뒤 headless를 강제로 다시 설치한다(삭제하면 공유 파일도 함께 지워지기 때문).
dedupe_cv() {  # 인자: pip을 실행할 수 있는 명령, 예: python -m pip / pipx runpip rea-video
  if "$@" show opencv-python >/dev/null 2>&1; then
    "$@" uninstall -y opencv-python >/dev/null
    "$@" install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5" >/dev/null
    echo "중복된 opencv-python을 제거하고 opencv-python-headless만 남겼습니다"
  fi
}

# 플러그인 디렉터리는 업그레이드·제거 때 바뀐다. 여기서 설치할 때 CLI는 이 디렉터리를 참조하지 않으며, skill도 플러그인이 직접 제공한다.
EDITABLE="-e"
VENV="$ROOT/.venv"
PLUGIN_COPY=0
case "$ROOT" in
  */plugins/cache/*|*/plugins/marketplaces/*|*/.tmp/marketplaces/*)
    EDITABLE=""
    VENV="$HOME/.local/share/rea-video/venv"
    PLUGIN_COPY=1
    ;;
esac

# ---- CLI 설치: pip -> (시스템 Python이 설치를 허용하지 않으면) pipx -> 독립 venv ----
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
if "$PY" -m pip install $EDITABLE "$ROOT[ocr]" 2>&1 | tee "$log"; [ "${PIPESTATUS[0]}" -eq 0 ]; then
  dedupe_cv "$PY" -m pip
elif grep -qi "externally-managed" "$log"; then
  echo "시스템 Python은 pip 직접 설치를 허용하지 않으므로(PEP 668), 격리된 환경을 사용합니다." >&2
  if command -v pipx >/dev/null 2>&1; then
    pipx install --force --python "$PY" $EDITABLE "$ROOT[ocr]" || install_failed
    dedupe_cv pipx runpip rea-video
  else
    mkdir -p "$(dirname "$VENV")"
    "$PY" -m venv "$VENV" || install_failed
    "$VENV/bin/python" -m pip install $EDITABLE "$ROOT[ocr]" || install_failed
    dedupe_cv "$VENV/bin/python" -m pip
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$VENV/bin/rea-video" "$HOME/.local/bin/rea-video"
    echo "${VENV}에 설치했고, 명령은 ~/.local/bin/rea-video에 링크했습니다"
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "⚠ ~/.local/bin이 PATH에 없습니다. shell 설정에 추가하세요." >&2 ;; esac
  fi
else
  install_failed
fi

if [ "$PLUGIN_COPY" -eq 1 ]; then
  echo "done. 실행해 보세요: rea-video --help"
  exit 0
fi

# ---- skill 링크: 이미 설치된 agent에만 링크한다(아무것도 없으면 ~/.claude/skills에 링크) ----
targets=()
for home in "$HOME/.claude" "$HOME/.codex" "$HOME/.agents" "$HOME/.gemini"; do
  [ -d "$home" ] && targets+=("$home/skills")
done
[ ${#targets[@]} -eq 0 ] && targets=("$HOME/.claude/skills")
for dir in "${targets[@]}"; do
  mkdir -p "$dir"
  dest="$dir/rea-video"
  if [ -e "$dest" ] && [ ! -L "$dest" ]; then
    # ln -sfn은 실제 디렉터리를 만나면 그 안에 링크를 만들고도 성공으로 보고한다
    echo "⚠ $dest 은(는) 실제 디렉터리입니다(예전에 수동으로 복사한 것?). 건너뜁니다. 삭제하거나 이름을 바꾼 뒤 다시 실행하세요." >&2
    continue
  fi
  ln -sfn "$ROOT/skills/rea-video" "$dest"
  echo "linked $dest"
done
echo "done. 실행해 보세요: rea-video --help"
