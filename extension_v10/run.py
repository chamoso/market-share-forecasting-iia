"""Stage 10: eight learning rates and two widths on every panel, ten seeds."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, hashlib, argparse, importlib.util
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
V9 = ROOT.parent / "extension_v9"
seal = dict(line.split()[::-1] for line in (V9 / "protocol.sha256").read_text().splitlines())
assert hashlib.sha256((V9 / "run.py").read_bytes()).hexdigest() == seal["run.py"], "stage 9 run.py differs from its seal"
spec = importlib.util.spec_from_file_location("v9run", V9 / "run.py")
v9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)      # sealed stage 9 code, unmodified

PANELS = ("orange", "tuna", "aviation", "aviation2026", "vendors", "orange_mix", "tuna_mix")
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
v9.REAL = [(p, f, s) for p in PANELS for f in range(v9.FOLDS.get(p, 3)) for s in v9.SEEDS]
v9.RETAIL = PANELS                                    # every panel gets the full grid
v9.CONFIGS = dict(w32_lr2=(32, v9.BASE_LR), w32_lr8=(32, RATES), w128_lr8=(128, RATES))
_sources = v9.sealed_sources


def sources():
    out = _sources()
    for p in (ROOT / "run.py", ROOT / "PROTOCOL.md"):
        out[f"v10/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


v9.sealed_sources = sources

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="two epochs, output in smoke/, never analysed")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available() and not a.smoke:
        raise RuntimeError("Use a Slurm allocated GPU")
    folder = ROOT / ("smoke" if a.smoke else "results")
    folder.mkdir(exist_ok=True)
    v9.real(a.task, folder, dict(max_epochs=2) if a.smoke else {})
