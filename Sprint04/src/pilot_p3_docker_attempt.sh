#!/usr/bin/env bash
set -u

LOG_OUT="/workspace/Sprint04/logs/pilot_p3_docker_attempt.log"
mkdir -p "$(dirname "$LOG_OUT")"

{
echo "=================================================================="
echo "  PILOT P3 REAL ATTEMPT IN DOCKER LINUX CUDA (gsplat-sim:latest)"
echo "  Date: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "=================================================================="

echo ""
echo "[1] Container & GPU Environment"
uname -a
python --version
python - <<'PY'
import torch, gsplat
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "gpu:", torch.cuda.get_device_name(0))
print("gsplat:", gsplat.__version__)
PY

mkdir -p /tmp/p3_run && cd /tmp/p3_run

echo ""
echo "[2] Clone chengine/splatnav & chengine/safer-splat"
git clone --depth 1 https://github.com/chengine/splatnav.git 2>&1
echo "splatnav_commit=$(cd splatnav && git rev-parse --short HEAD)"
git clone --depth 1 https://github.com/chengine/safer-splat.git 2>&1
echo "safer_splat_commit=$(cd safer-splat && git rev-parse --short HEAD)"

echo ""
echo "[3] Inspect Splat-Nav map loader & dependencies"
echo "--- splatnav/README.md (Installation & Dependencies) ---"
grep -n -A 45 -i "Dependencies\|Install" splatnav/README.md | head -n 60
echo "--- splatnav/splat/splat_utils.py (first 80 lines) ---"
if [ -f splatnav/splat/splat_utils.py ]; then
    head -n 80 splatnav/splat/splat_utils.py
fi
echo "--- safer-splat/requirements.txt ---"
if [ -f safer-splat/requirements.txt ]; then
    cat safer-splat/requirements.txt
fi

echo ""
echo "[4] Attempt pip install nerfstudio (required by both Splat-Nav & SAFER-Splat) with dry-run & real install"
echo "--- pip install --dry-run nerfstudio==1.1.5 ---"
pip install --dry-run nerfstudio==1.1.5 2>&1 | tail -n 35
NS_DRY_RC=${PIPESTATUS[0]}
echo "NERFSTUDIO_DRYRUN_RC=${NS_DRY_RC}"

echo ""
echo "--- Attempt real pip install (timeout 180s): cvxpy clarabel nerfstudio --no-deps? First standard pip install nerfstudio==1.1.5 ---"
timeout 180 pip install --no-cache-dir nerfstudio==1.1.5 2>&1 | tail -n 50
NS_INST_RC=${PIPESTATUS[0]}
echo "NERFSTUDIO_INSTALL_RC=${NS_INST_RC}"

echo ""
echo "[5] Check post-install versions (did nerfstudio break gsplat 1.5.3 / torch 2.4.0?)"
python - <<'PY'
import importlib
for mod in ("torch", "gsplat", "nerfstudio", "cvxpy", "clarabel", "polytope", "casadi"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod}: OK ({getattr(m, '__version__', 'no __version__')})")
    except Exception as e:
        print(f"{mod}: FAIL ({type(e).__name__}: {e})")
PY

echo ""
echo "[6] Attempt importing Splat-Nav & loading /workspace/models/room0.ply directly"
cd /tmp/p3_run/splatnav
python - <<'PY'
import traceback
print("--- Test A: import splat.splat_utils.GSplatLoader ---")
try:
    from splat.splat_utils import GSplatLoader
    print("Import GSplatLoader: OK")
    print("--- Test B: load standalone 3DGS .ply (/workspace/models/room0.ply) ---")
    loader = GSplatLoader("/workspace/models/room0.ply", device="cuda:0")
    print("Loaded PLY:", loader)
except Exception as e:
    print(f"ERROR ({type(e).__name__}): {e}")
    traceback.print_exc()
PY

echo ""
echo "[7] Attempt importing SAFER-Splat & loading /workspace/models/room0.ply directly"
cd /tmp/p3_run/safer-splat
ls -la
python - <<'PY'
import traceback, glob
print("Python files in safer-splat:", sorted(glob.glob("**/*.py", recursive=True))[:20])
try:
    from splat.splat_utils import GSplatLoader
    loader = GSplatLoader("/workspace/models/room0.ply", device="cuda:0")
    print("SAFER-Splat Loaded PLY:", loader)
except Exception as e:
    print(f"SAFER-Splat ERROR ({type(e).__name__}): {e}")
    traceback.print_exc()
PY

echo ""
echo "=================================================================="
echo "  END OF PILOT P3 DOCKER CUDA PROBE"
echo "=================================================================="
} 2>&1 | tee "$LOG_OUT"
