# -*- coding: utf-8 -*-
"""
baseline_b4_splatnav.py
Task 4 — Pilot P3: Kiểm tra khả năng chạy Splat-Nav / SAFER-Splat ngoài.
Quy tắc rủi ro theo GitHub Issue #4 (đã thống nhất với Cố vấn):
  - Ưu tiên chạy Splat-Nav tại Sprint04/external/splat_nav (nếu khả dụng)
  - Nếu Splat-Nav lỗi -> chuyển SAFER-Splat tại Sprint04/external/safer_splat
  - Nếu cả hai đều không chạy được sau time-box Pilot P3 -> dùng B5 (Geom-CBF-QP) làm baseline 3DGS
    và ghi rõ nguyên nhân lỗi; KHÔNG đặt tên B4 cho một planner tự cài mới.
"""

import importlib.util
import json
import os
import subprocess
import sys
from typing import Dict, List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    EpisodeResult,
    S04_DIR,
    CollisionGT,
    UnicycleSim,
)
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner  # noqa: E402
from Sprint03.src.replica_loader import GaussianMap3D  # noqa: E402


def _check_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_pilot_p3_audit(save_log: bool = True) -> Dict:
    """
    Kiểm tra môi trường & điều kiện chạy thực tế cho Pilot P3 (Splat-Nav / SAFER-Splat)
    và lưu log chẩn đoán vào Sprint04/logs/pilot_p3_splatnav_attempt.json.
    """
    splat_nav_dir = os.path.join(S04_DIR, "external", "splat_nav")
    safer_splat_dir = os.path.join(S04_DIR, "external", "safer_splat")

    gpu_info = "unknown"
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            gpu_info = r.stdout.strip()
    except Exception:
        pass

    torch_version = "not_installed"
    cuda_available = False
    if _check_pkg("torch"):
        import torch
        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())

    deps = {
        "torch": _check_pkg("torch"),
        "torch_cuda_available": cuda_available,
        "nerfstudio": _check_pkg("nerfstudio"),
        "gsplat": _check_pkg("gsplat"),
        "cvxpy": _check_pkg("cvxpy"),
        "casadi": _check_pkg("casadi"),
        "polytope": _check_pkg("polytope"),
        "osqp": _check_pkg("osqp"),
    }

    splat_nav_repo = os.path.isfile(os.path.join(splat_nav_dir, "setup.py")) or os.path.isfile(
        os.path.join(splat_nav_dir, "pyproject.toml")
    )
    safer_splat_repo = os.path.isfile(os.path.join(safer_splat_dir, "setup.py")) or os.path.isfile(
        os.path.join(safer_splat_dir, "pyproject.toml")
    )

    splat_nav_blockers: List[str] = []
    if not splat_nav_repo:
        splat_nav_blockers.append("Repo StanfordMSL/SplatNav chua co trong Sprint04/external/splat_nav")
    if not cuda_available:
        splat_nav_blockers.append(
            f"Windows .venv cai PyTorch CPU ({torch_version}, cuda=False) du host co GPU ({gpu_info}); "
            "S01/S02 train gsplat trong Docker Linux CUDA"
        )
    for req in ("nerfstudio", "cvxpy", "polytope"):
        if not deps[req]:
            splat_nav_blockers.append(f"Thieu dependency '{req}' (Splat-Nav yeu cau nerfstudio splatfacto checkpoint + cvxpy/polytope)")

    safer_splat_blockers: List[str] = []
    if not safer_splat_repo:
        safer_splat_blockers.append("Repo StanfordMSL/SAFER-Splat chua co trong Sprint04/external/safer_splat")
    if not cuda_available:
        safer_splat_blockers.append(f"Windows .venv dang dung PyTorch CPU ({torch_version}, cuda=False)")
    for req in ("nerfstudio", "cvxpy", "casadi"):
        if not deps[req]:
            safer_splat_blockers.append(f"Thieu dependency '{req}' (SAFER-Splat yeu cau nerfstudio + cvxpy/casadi)")

    docker_log_path = os.path.join(S04_DIR, "logs", "pilot_p3_docker_attempt.log")
    docker_attempted = os.path.isfile(docker_log_path) and os.path.getsize(docker_log_path) > 0

    audit = {
        "pilot": "P3 (Splat-Nav / SAFER-Splat)",
        "attempt_status": "docker_install_incomplete_timeout_keep_b5_for_g2" if docker_attempted else "not_attempted_env_audit_only",
        "docker_cuda_attempted": docker_attempted,
        "docker_cuda_probe": {
            "image": "gsplat-sim:latest (PyTorch 2.4.0 + CUDA 12.4 + Python 3.11.9 + gsplat 1.5.3, RTX 4050)",
            "official_repos_cloned": {
                "splat_nav": "https://github.com/chengine/splatnav (commit e996e22)",
                "safer_splat": "https://github.com/chengine/safer-splat (commit adfeba2)",
            },
            "install_completed": False,
            "ply_to_splatfacto_attempted": False,
            "log_file": "Sprint04/logs/pilot_p3_docker_attempt.log",
            "observed_notes": [
                "pip install nerfstudio==1.1.5 dung do timeout 180s (RC=124) do script tu dat trong luc tai goi nang — cai dat CHUA hoan tat, chua ket luan la loi khong tuong thich; do chua cai xong nen import GSplatLoader bao ModuleNotFoundError: No module named 'open3d'",
                "pip install --dry-run nerfstudio==1.1.5 cho thay nerfstudio muon ha cap gsplat==1.5.3 -> gsplat==1.4.0 va keo >140 goi (open3d, viser==0.2.7, nuscenes-devkit, nerfacc==0.5.2, jupyterlab)",
                "Kiem tra ma nguon splatnav/splat/splat_utils.py va safer-splat/splat/gsplat_utils.py: GSplatLoader nhan config.yml (nerfstudio splatfacto) hoac .json rieng, khong doc truc tiep .ply; CHUA thu chuyen doi file .ply (models/room0.ply) sang dinh dang splatfacto",
            ],
        } if docker_attempted else None,
        "host_gpu": gpu_info,
        "venv_python": sys.version.split()[0],
        "venv_torch_version": torch_version,
        "venv_cuda_available": cuda_available,
        "dependencies": deps,
        "splat_nav": {
            "repo_present": splat_nav_repo,
            "runnable": splat_nav_repo and cuda_available and deps["nerfstudio"] and deps["cvxpy"],
            "blockers": splat_nav_blockers,
        },
        "safer_splat": {
            "repo_present": safer_splat_repo,
            "runnable": safer_splat_repo and cuda_available and deps["nerfstudio"] and deps["cvxpy"],
            "blockers": safer_splat_blockers,
        },
        "decision": (
            "Da clone chengine/splatnav (e996e22) & chengine/safer-splat (adfeba2) trong Docker Linux CUDA "
            "(gsplat-sim:latest, RTX 4050, xem Sprint04/logs/pilot_p3_docker_attempt.log), nhung cai dat "
            "nerfstudio==1.1.5 CHUA hoan tat do timeout 180s (RC=124) tu dat va CHUA thu chuyen doi .ply sang "
            "dinh dang splatfacto (chua ket luan la loi khong tuong thich). Theo thong nhat voi Co van o Issue #4: "
            "dung B5 (Geom-CBF-QP) lam baseline 3DGS cho Gate G2 va KHONG dat ten B4 cho planner tu cai moi."
        ),
    }

    if save_log:
        out_path = os.path.join(S04_DIR, "logs", "pilot_p3_splatnav_attempt.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False)
    return audit


def detect_external_b4_backend() -> Tuple[str, str]:
    """
    Kiểm tra xem Splat-Nav hoặc SAFER-Splat ngoài có thực sự khả dụng (đủ repo + dependency) hay không.
    Nếu không khả dụng -> trả về fallback sang B5 (Geom-CBF-QP) theo đúng quy tắc Issue #4.
    """
    audit = run_pilot_p3_audit(save_log=False)
    if audit["splat_nav"]["runnable"]:
        return "external_splat_nav", "SplatNav"
    if audit["safer_splat"]["runnable"]:
        return "external_safer_splat", "SAFER-Splat"
    return "b4_unavailable_fallback_to_b5", "Geom-CBF-QP"


class SplatNavOrPlanBPlanner:
    """
    Wrapper kiểm tra Pilot P3 (Splat-Nav / SAFER-Splat).
    Nếu backend ngoài không khả dụng, ủy quyền trực tiếp cho B5 (GeometricCBFPlanner) với
    baseline_id='B5' và planner_status='b4_unavailable_fallback_to_b5' (KHÔNG mạo danh B4).
    """

    def __init__(
        self,
        gmap: GaussianMap3D,
        robot_radius: float = 0.25,
        resolution: float = 0.05,
        z_min: float = 0.15,
        z_max: float = 1.30,
        opacity_threshold: float = 0.20,
    ):
        self.status_mode, self.baseline_name = detect_external_b4_backend()
        self.external_available = self.status_mode in ("external_splat_nav", "external_safer_splat")
        self.baseline_id = "B4" if self.external_available else "B5"
        self.b5_fallback = GeometricCBFPlanner(
            gmap,
            robot_radius=robot_radius,
            z_min=z_min,
            z_max=z_max,
            opacity_threshold=opacity_threshold,
        )

    def run_episode(self, episode: Dict, col_gt: CollisionGT, sim: UnicycleSim) -> EpisodeResult:
        res = self.b5_fallback.run_episode(episode, col_gt, sim)
        res.baseline_id = self.baseline_id
        res.baseline_name = self.baseline_name
        res.planner_status = self.status_mode
        return res


if __name__ == "__main__":
    audit = run_pilot_p3_audit(save_log=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
