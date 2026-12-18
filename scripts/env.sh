# Sourced by the other scripts: make `python` the interpreter that has PyTorch.
# vast.ai images keep it in a venv (/venv/main) that a new tmux window may not activate, and some images
# have only `python3`. Set PYTHON=/path/to/python to choose one yourself.
_has_torch() { command -v "$1" >/dev/null 2>&1 && "$1" -c "import torch" >/dev/null 2>&1; }

if [ -n "${PYTHON:-}" ]; then
  eval "python() { \"$PYTHON\" \"\$@\"; }"; export -f python
elif ! _has_torch python && ! _has_torch python3; then
  for _act in /venv/main/bin/activate /venv/*/bin/activate /opt/conda/bin/activate; do
    [ -f "$_act" ] || continue
    set +u; source "$_act"; set -u
    if _has_torch python || _has_torch python3; then break; fi
  done
fi
if ! _has_torch python && _has_torch python3; then
  python() { python3 "$@"; }; export -f python
fi

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "ERROR: no Python with PyTorch found (tried python, python3, /venv/*, /opt/conda)." >&2
  echo "Use the vast.ai PyTorch template, activate the environment that has torch, or set PYTHON=/path/to/python." >&2
  exit 1
fi
echo "==> python: $(python -c 'import sys, torch; print(sys.executable, "| torch", torch.__version__)')"
