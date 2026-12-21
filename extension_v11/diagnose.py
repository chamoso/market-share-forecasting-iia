"""Stage 11, descriptive and post hoc: how far the fitted vendor models move from persistence.

Not part of the sealed protocol. Uses the stored fits and the panel only; nothing is refitted.
"""
import json, glob, hashlib, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
spec = importlib.util.spec_from_file_location("v11run", ROOT / "run.py")
v11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v11)
from share_models import losses

S = json.loads((ROOT / "summary.json").read_text())["vendors"]["configs"]
d, meta = v11.v7.load(v11.v7.PANELS["vendors"])
t = d["times"]
val_pers = []
for fold in range(3):                                   # persistence on the strict validation blocks
    cfg = v11.v7.strict_fold(meta["folds"][fold], 12, v11.v7.VAL_LENGTH["vendors"])
    va = (t > cfg["train_end"]) & (t <= cfg["val_end"])
    val_pers.append(float(losses(d["y"][va].astype(float), d["X"][va][:, 0, :].astype(float))["tv"].mean()))
out = dict(validation_persistence_tv=float(np.mean(val_pers)), configs={})
for config, c in S.items():
    res = {}
    for fam in ("non_iia", "iia"):
        model = c[f"best_{fam}"]
        val, test, gap, corr, epoch0, n = [], [], [], [], 0, 0
        for f in sorted(glob.glob(str(ROOT / "results/vendors_f*_s*.json"))):
            m = json.loads(Path(f).read_text()); z = np.load(f[:-5] + ".npz")
            r = next(r for r in m["records"] if r["model"] == model and r["config"] == config)
            l, p = z[f"{model}|{config}|tv"], z["persistence_tv"]
            val.append(r["validation_tv"]); test.append(r["metrics"]["tv"])
            gap.append(float(np.abs(l - p).mean())); corr.append(float(np.corrcoef(l, p)[0, 1]))
            epoch0 += r["best_epoch"] == 0; n += 1
        res[fam] = dict(model=model, validation_tv=float(np.mean(val)), test_tv=float(np.mean(test)),
                        mean_abs_loss_gap_to_persistence=float(np.mean(gap)),
                        loss_correlation_with_persistence=float(np.mean(corr)),
                        initial_checkpoint_selected=int(epoch0), fits=n)
    res["test_persistence_tv"] = c["persistence"]["tv_persistence"]
    out["configs"][config] = res
    print(config, json.dumps(res))
print("validation persistence", out["validation_persistence_tv"], val_pers)
(ROOT / "diagnose.json").write_text(json.dumps(out, indent=1))
