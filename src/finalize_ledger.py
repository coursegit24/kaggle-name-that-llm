"""Record the calibration study and fix the deployment rule (weights only, no class bias)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_experiments as C
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score as ba
from scipy.special import softmax
RES = C.RES
train = pd.read_csv(os.path.join(C.DATA, "train.csv")); y = LabelEncoder().fit_transform(train.model)
folds = np.load(os.path.join(RES, "cv_folds.npy"))
names = ["lr", "sgd_log", "cnb", "linsvc", "lgbm", "mlp"]
z = np.load(os.path.join(RES, "ckpt_s3.npz")); o3 = {n: z[n] for n in names}
L = json.load(open(os.path.join(RES, "experiment_ledger.json")))

regs = [0.0, 0.002, 0.01, 0.03, 0.1, 0.3, 1.0, None]
rng = np.random.default_rng(C.SEED); cands = C.weight_candidates(len(names), rng)
pred = {r: np.zeros(len(y), int) for r in regs}; predsel = np.zeros(len(y), int); chosen = []
for k in range(5):
    inner = folds != k; held = folds == k
    best = (-1, None, None)
    for mode in ("prob", "log"):
        for w in cands:
            S = C.combine(o3, names, w, mode); s = C.bal_acc_from_scores(S[inner], y[inner])
            if s > best[0]: best = (s, w, mode)
    _, w, mode = best; S = C.combine(o3, names, w, mode)
    P = softmax(S, axis=1) if mode == "log" else S
    sc = {r: [] for r in regs}
    for j in range(5):
        if j == k: continue
        fit = inner & (folds != j); ev = folds == j
        for r in regs:
            b = np.zeros(18) if r is None else C.fit_class_bias(P[fit], y[fit], 18, reg=r)
            sc[r].append(ba(y[ev], (np.log(np.clip(P[ev], 1e-12, 1)) + b).argmax(1)))
    ms = {r: float(np.mean(v)) for r, v in sc.items()}
    rsel = max(regs, key=lambda r: (ms[r], 0 if r is None else -1))
    chosen.append({"outer_fold": k, "selected": "no_bias" if rsel is None else rsel})
    for r in regs:
        b = np.zeros(18) if r is None else C.fit_class_bias(P[inner], y[inner], 18, reg=r)
        pred[r][held] = (np.log(np.clip(P[held], 1e-12, 1)) + b).argmax(1)
    b = np.zeros(18) if rsel is None else C.fit_class_bias(P[inner], y[inner], 18, reg=rsel)
    predsel[held] = (np.log(np.clip(P[held], 1e-12, 1)) + b).argmax(1)

def entry(desc, p, extra=None):
    pf = [ba(y[folds == k], p[folds == k]) for k in range(5)]
    d = {"description": desc, "oof_balanced_accuracy": round(float(ba(y, p)), 5),
         "per_fold": [round(float(x), 5) for x in pf], "fold_std": round(float(np.std(pf)), 5)}
    d.update(extra or {})
    return d
L["stages"]["calibration_study_nested_reg"] = {
    "description": "Nested class-bias calibration with L2 regularization strength reg on the bias vector (None = no bias); weights chosen on the other folds",
    "by_reg": {("no_bias" if r is None else str(r)): round(float(ba(y, pred[r])), 5) for r in regs}}
L["stages"]["calibration_study_inner_selected_reg"] = entry(
    "Bias regularization (incl. no bias) selected per outer fold by an inner leave-one-fold-out loop over the other folds", predsel,
    {"inner_selection": chosen})
final = L["stages"]["ablation_nested_weights_only"]
L["stages"]["stage3_final_nested_ensemble"] = dict(final, description="FINAL: nested multi-family ensemble, blend weights/mode selected per outer fold on the other folds' OOF; class-bias calibration evaluated but not applied because every nested calibration variant scored lower")
L["final_cv_balanced_accuracy"] = final["oof_balanced_accuracy"]

# deployment: weights/mode on full OOF, no class bias
rng = np.random.default_rng(C.SEED); best = (-1, None, None)
for mode in ("prob", "log"):
    for w in [C.weight_candidates(len(names), rng)]:
        for ww in w:
            s = C.bal_acc_from_scores(C.combine(o3, names, ww, mode), y)
            if s > best[0]: best = (s, ww, mode)
L["deployment"] = {"mode": best[2], "weights": {n: round(float(x), 4) for n, x in zip(names, best[1])},
                   "class_bias": "none (nested calibration did not improve OOF balanced accuracy)",
                   "full_oof_tuned_score_optimistic": round(float(best[0]), 5),
                   "note": "weights fitted on full OOF for test-time inference only; reported CV is the nested estimate"}
json.dump(L, open(os.path.join(RES, "experiment_ledger.json"), "w"), indent=2)
for k, v in L["stages"].items(): print(k, v.get("oof_balanced_accuracy"), v.get("by_reg", ""))
print(json.dumps(L["deployment"]))
