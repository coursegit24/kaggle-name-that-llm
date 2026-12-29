"""Stage 3: diverse multi-family ensemble + nested balanced-accuracy calibration.

Reuses the locked folds (results/cv_folds.npy) and the Stage 2 checkpoint
(results/ckpt_s2.npz = OOF probabilities of multi-view TF-IDF + stylometry + LR),
so Stages 0-2 are never recomputed. The five outer folds run in parallel.

Per outer fold (fit strictly on the training folds):
  lr       : reused from ckpt_s2 (identical features/model)
  sgd_log  : SGDClassifier(log_loss) on multi-view TF-IDF + stylometry
  cnb      : ComplementNB on the non-negative multi-view TF-IDF block only
  linsvc   : LinearSVC on multi-view TF-IDF + stylometry, softmax over margins
  lgbm     : LightGBM on TruncatedSVD(100) of the sparse block + stylometry
  mlp      : MLPClassifier on the same dense block
Ensemble weights and per-class log-probability biases are selected, for each
outer fold, only on the OOF predictions of the other four folds.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_experiments as C
from cv_experiments import (RES, SEED, N_SPLITS, STYLO_WEIGHT, build_fold_features, dense_features,
                            proba_aligned, nested_ensemble, combine, weight_candidates,
                            fit_class_bias, bal_acc_from_scores)
from features import stylometry_frame, StyloScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report
from scipy.special import softmax
import lightgbm as lgb

N_STYLO = 125
SVD_DIM = 100
FAMILIES = ["lr", "sgd_log", "cnb", "linsvc", "lgbm", "mlp"]


def run_fold(k, train, y, folds, stylo, n_classes):
    t0 = time.time()
    texts = train["text"].fillna("").tolist()
    tr = np.where(folds != k)[0]; va = np.where(folds == k)[0]
    Xtr, Xva = build_fold_features([texts[i] for i in tr], [texts[i] for i in va],
                                   stylo.iloc[tr], stylo.iloc[va], "multi", True)
    out = {"va": va}
    # ComplementNB: non-negative TF-IDF block only (drop the signed, scaled stylometry block)
    nsp = Xtr.shape[1] - N_STYLO
    clf = ComplementNB(alpha=0.3).fit(Xtr[:, :nsp], y[tr])
    out["cnb"] = proba_aligned(clf, Xva[:, :nsp], n_classes)
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=60, tol=1e-4, random_state=SEED).fit(Xtr, y[tr])
    out["sgd_log"] = proba_aligned(clf, Xva, n_classes)
    clf = LinearSVC(C=0.5, dual=True, max_iter=5000).fit(Xtr, y[tr])
    out["linsvc"] = proba_aligned(clf, Xva, n_classes)
    Dtr, Dva = dense_features(Xtr, Xva, stylo.iloc[tr], stylo.iloc[va], n_comp=SVD_DIM)
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=15,
                             colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                             random_state=SEED, n_jobs=2, verbose=-1).fit(Dtr, y[tr])
    out["lgbm"] = proba_aligned(clf, Dva, n_classes)
    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, learning_rate_init=1e-3, max_iter=400,
                        early_stopping=True, random_state=SEED).fit(Dtr, y[tr])
    out["mlp"] = proba_aligned(clf, Dva, n_classes)
    print(f"  fold {k} done ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    t0 = time.time()
    train = pd.read_csv(os.path.join(C.DATA, "train.csv"))
    le = LabelEncoder().fit(train["model"])
    y = le.transform(train["model"]); classes = list(le.classes_); n_classes = len(classes)
    folds_locked = np.load(os.path.join(RES, "cv_folds.npy"))
    folds = C.make_folds(train)
    assert np.array_equal(folds, folds_locked), "fold mismatch"
    folds = folds_locked
    stylo = stylometry_frame(train["text"].fillna("").tolist())
    assert stylo.shape[1] == N_STYLO

    ck = {s: np.load(os.path.join(RES, f"ckpt_{s}.npz"))["lr"] for s in ("s0", "s1", "s2")}
    ledger = {"metric": "balanced_accuracy",
              "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) grouped by prompt_id",
              "prompt_leakage_check": "passed: no prompt_id appears in both train and validation of any fold",
              "n_train": int(len(train)), "n_prompts": int(train.prompt_id.nunique()), "n_classes": n_classes,
              "classes": classes, "fold_sizes": {int(k): int((folds == k).sum()) for k in range(N_SPLITS)},
              "stages": {}}

    def record(name, desc, pred_or_p, extra=None):
        pred = pred_or_p if pred_or_p.ndim == 1 else pred_or_p.argmax(1)
        score = balanced_accuracy_score(y, pred)
        per_fold = [balanced_accuracy_score(y[folds == k], pred[folds == k]) for k in range(N_SPLITS)]
        d = {"description": desc, "oof_balanced_accuracy": round(float(score), 5),
             "per_fold": [round(float(x), 5) for x in per_fold], "fold_std": round(float(np.std(per_fold)), 5)}
        if extra: d.update(extra)
        ledger["stages"][name] = d
        print(name, d["oof_balanced_accuracy"], d["per_fold"], flush=True)
        return pred

    record("stage0_baseline", "Word TF-IDF (1-2) + LogisticRegression(C=4) [reused ckpt_s0]", ck["s0"])
    record("stage1_multiview", "Multi-view TF-IDF (word 1-3, case-preserved word 1-2, char_wb 2-5, char 2-6) + LogisticRegression(C=4) [reused ckpt_s1]", ck["s1"])
    record("stage2_multiview_stylometry", f"Stage 1 features + {N_STYLO} original stylometry/discourse features (scaled, weight {STYLO_WEIGHT}) + LogisticRegression(C=4) [reused ckpt_s2]",
           ck["s2"], {"n_stylometry_features": N_STYLO})
    ledger["stages"]["ablation_stylometry_only"] = {
        "description": "Original stylometry/discourse features alone + LogisticRegression(C=1) (computed in the earlier run)",
        "oof_balanced_accuracy": 0.30673, "per_fold": [0.28161, 0.32593, 0.31667, 0.31481, 0.29444]}

    print("Stage 3", flush=True)
    ck3 = os.path.join(RES, "ckpt_s3.npz")
    if os.path.exists(ck3):
        z = np.load(ck3); o3 = {m: z[m] for m in FAMILIES}
    else:
        res = Parallel(n_jobs=N_SPLITS)(delayed(run_fold)(k, train, y, folds, stylo, n_classes) for k in range(N_SPLITS))
        o3 = {m: np.zeros((len(train), n_classes)) for m in FAMILIES}
        o3["lr"] = ck["s2"].copy()
        for r in res:
            for m in FAMILIES[1:]:
                o3[m][r["va"]] = r[m]
        np.savez_compressed(ck3, **o3)
    print(f"stage3 oof ready ({time.time()-t0:.0f}s)", flush=True)

    singles = {m: round(float(balanced_accuracy_score(y, o3[m].argmax(1))), 5) for m in FAMILIES}
    print("singles", singles, flush=True)
    names = FAMILIES
    pred, choices = nested_ensemble(o3, names, y, folds, n_classes)
    final_pred = record("stage3_ensemble_calibrated",
                        "Nested multi-family ensemble (LR [Stage 2 OOF], SGD log-loss, ComplementNB, LinearSVC w/ softmax margins, LightGBM & MLP on SVD(100)+stylometry) with per-fold weight selection and class-bias calibration fitted only on the other folds",
                        pred, {"single_model_oof": singles, "nested_choices": choices})
    avg = sum(o3[n] for n in names) / len(names)
    record("ablation_uniform_ensemble", "Uniform probability average of the six Stage 3 families (no tuning)", avg)
    # nested weights only (no class bias) to isolate calibration effect
    rng = np.random.default_rng(SEED); cands = weight_candidates(len(names), rng)
    pred_w = np.zeros(len(y), dtype=int)
    for k in range(N_SPLITS):
        inner = folds != k; best = (-1, None, None)
        for mode in ("prob", "log"):
            for w in cands:
                S = combine(o3, names, w, mode)
                s = bal_acc_from_scores(S[inner], y[inner])
                if s > best[0]: best = (s, w, mode)
        S = combine(o3, names, best[1], best[2]); pred_w[folds == k] = S[folds == k].argmax(1)
    record("ablation_nested_weights_only", "Nested ensemble weight selection without class-bias calibration", pred_w)

    # deployment weights/bias for test inference (fit on full OOF; CV score above is the nested estimate)
    rng = np.random.default_rng(SEED)
    best = (-1, None, None)
    for mode in ("prob", "log"):
        for w in weight_candidates(len(names), rng):
            s = bal_acc_from_scores(combine(o3, names, w, mode), y)
            if s > best[0]: best = (s, w, mode)
    S = combine(o3, names, best[1], best[2])
    b = fit_class_bias(softmax(S, axis=1) if best[2] == "log" else S, y, n_classes, reg=0.002)
    ledger["deployment"] = {"mode": best[2], "weights": {n: round(float(x), 4) for n, x in zip(names, best[1])},
                            "bias": [round(float(x), 3) for x in b], "bias_classes": classes,
                            "note": "fitted on full OOF for test-time inference only; the stage 3 CV score is the nested estimate"}
    ledger["deployment"]["full_oof_tuned_score_optimistic"] = round(float(bal_acc_from_scores(S + b, y)), 5)

    cm = confusion_matrix(y, final_pred)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(RES, "confusion_matrix_stage3.csv"))
    rep = classification_report(y, final_pred, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(os.path.join(RES, "per_class_report_stage3.csv"))
    pd.DataFrame({"id": train["id"], "prompt_id": train["prompt_id"], "fold": folds, "true": train["model"],
                  "pred_stage3": le.inverse_transform(final_pred)}).to_csv(os.path.join(RES, "oof_predictions.csv"), index=False)
    np.savez_compressed(os.path.join(RES, "oof_stage3_probs.npz"), **o3)
    ledger["runtime_sec_stage3"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, "experiment_ledger.json"), "w") as f:
        json.dump(ledger, f, indent=2)
    print("done", ledger["runtime_sec_stage3"], "s", flush=True)
    print(json.dumps(ledger["deployment"], indent=1))


if __name__ == "__main__":
    main()
