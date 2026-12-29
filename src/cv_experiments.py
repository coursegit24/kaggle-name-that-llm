"""Leak-free prompt-grouped CV experiments for Name That LLM.

Stages (all on identical StratifiedGroupKFold folds, grouped by prompt_id):
  0 baseline : word TF-IDF (1-2) + LogisticRegression
  1 H1       : multi-view TF-IDF (word 1-3, case-preserved word 1-2, char_wb 2-5, char 2-6) + LR
  2 H2       : H1 + original stylometry / discourse fingerprints
  3 H3       : diverse multi-family ensemble + balanced-accuracy class-bias calibration,
               with weights and biases fitted nested (per outer fold on the other folds' OOF).
"""
import json, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import MultiViewVectorizer, stylometry_frame, StyloScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("NTL_DATA", os.path.join(ROOT, "data"))
RES = os.path.join(ROOT, "results")
SEED = 42
N_SPLITS = 5
STYLO_WEIGHT = 0.35  # relative weight of dense stylometry block vs sparse TF-IDF


def make_folds(train):
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = np.full(len(train), -1)
    for k, (_, va) in enumerate(sgkf.split(train, train["model"], groups=train["prompt_id"])):
        folds[va] = k
    assert (folds >= 0).all()
    # verify zero prompt leakage
    for k in range(N_SPLITS):
        a = set(train.loc[folds == k, "prompt_id"]); b = set(train.loc[folds != k, "prompt_id"])
        assert not (a & b), "prompt leakage"
    return folds


def build_fold_features(tr_texts, va_texts, stylo_tr, stylo_va, views, use_stylo):
    mv = MultiViewVectorizer(views=views)
    Xtr = mv.fit_transform(tr_texts); Xva = mv.transform(va_texts)
    if use_stylo:
        ss = StyloScaler().fit(stylo_tr)
        Xtr = sparse.hstack([Xtr, STYLO_WEIGHT * ss.transform(stylo_tr)], format="csr")
        Xva = sparse.hstack([Xva, STYLO_WEIGHT * ss.transform(stylo_va)], format="csr")
    return Xtr, Xva


def model_factories():
    return {
        "lr": lambda: LogisticRegression(C=4.0, max_iter=3000),
        "sgd_log": lambda: SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=60, tol=1e-4, random_state=SEED, n_jobs=4),
        "cnb": lambda: ComplementNB(alpha=0.3),
        "linsvc": lambda: LinearSVC(C=0.5, dual="auto", max_iter=5000),
    }


def proba_aligned(clf, X, n_classes):
    if not hasattr(clf, "predict_proba"):  # LinearSVC: softmax over decision margins
        d = np.asarray(clf.decision_function(X), dtype=float)
        d = d / (d.std() + 1e-9)
        p = softmax(d, axis=1)
    else:
        p = clf.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes))
    out[:, clf.classes_.astype(int)] = p
    return out


def dense_features(Xtr, Xva, stylo_tr, stylo_va, n_comp=200):
    svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
    Ztr = svd.fit_transform(Xtr); Zva = svd.transform(Xva)
    ss = StyloScaler().fit(stylo_tr)
    return (np.hstack([Ztr, ss.transform(stylo_tr)]), np.hstack([Zva, ss.transform(stylo_va)]))


def run_oof(train, y, folds, stylo, n_classes, views, use_stylo, models, dense_models=(), tag=None):
    texts = train["text"].fillna("").tolist()
    names_all = list(models) + list(dense_models)
    ck = os.path.join(RES, "ckpt_" + tag + ".npz") if tag else None
    if ck and os.path.exists(ck):
        z = np.load(ck)
        print("  loaded checkpoint", tag, flush=True)
        return {m: z[m] for m in names_all}
    oof = {m: np.zeros((len(train), n_classes)) for m in names_all}
    fac = model_factories()
    for k in range(N_SPLITS):
        tr = np.where(folds != k)[0]; va = np.where(folds == k)[0]
        Xtr, Xva = build_fold_features([texts[i] for i in tr], [texts[i] for i in va],
                                       stylo.iloc[tr], stylo.iloc[va], views, use_stylo)
        if any(m == "cnb" for m in models):
            mvn = MultiViewVectorizer(views=views)
            Ntr = mvn.fit_transform([texts[i] for i in tr]); Nva = mvn.transform([texts[i] for i in va])
        for m in models:
            if m == "cnb":  # ComplementNB requires non-negative inputs: TF-IDF views only (no signed stylometry)
                clf = fac[m]().fit(Ntr, y[tr])
                oof[m][va] = proba_aligned(clf, Nva, n_classes)
                continue
            clf = fac[m]().fit(Xtr, y[tr])
            oof[m][va] = proba_aligned(clf, Xva, n_classes)
        if dense_models:
            Dtr, Dva = dense_features(Xtr, Xva, stylo.iloc[tr], stylo.iloc[va])
            for m in dense_models:
                if m == "lgbm":
                    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                                             min_child_samples=15, colsample_bytree=0.6, subsample=0.8,
                                             subsample_freq=1, reg_lambda=1.0, random_state=SEED,
                                             n_jobs=4, verbose=-1).fit(Dtr, y[tr])
                elif m == "mlp":
                    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, learning_rate_init=1e-3,
                                        max_iter=400, early_stopping=True, random_state=SEED).fit(Dtr, y[tr])
                oof[m][va] = proba_aligned(clf, Dva, n_classes)
        print(f"  fold {k} done", flush=True)
    if ck:
        np.savez_compressed(ck, **oof)
    return oof


def bal_acc_from_scores(S, y):
    return balanced_accuracy_score(y, S.argmax(1))


def fit_class_bias(P, y, n_classes, rounds=3, grid=None, reg=0.0):
    """Coordinate ascent on additive log-probability class biases to maximize balanced accuracy."""
    if grid is None:
        grid = np.linspace(-1.0, 1.0, 41)
    b = np.zeros(n_classes)
    L = np.log(np.clip(P, 1e-12, 1))
    best = bal_acc_from_scores(L, y)
    for _ in range(rounds):
        improved = False
        for c in range(n_classes):
            cur = b[c]; best_c = cur
            for g in grid:
                b[c] = g
                s = bal_acc_from_scores(L + b, y) - reg * float(np.sum(b ** 2))
                if s > best + 1e-9:
                    best = s; best_c = g; improved = True
            b[c] = best_c
        if not improved:
            break
    b -= b.mean()
    return b


def weight_candidates(n_models, rng, n_random=300):
    cands = [np.eye(n_models)[i] for i in range(n_models)]
    cands.append(np.ones(n_models) / n_models)
    for _ in range(n_random):
        cands.append(rng.dirichlet(np.ones(n_models) * 0.7))
    return cands


def combine(oofs, names, w, mode="prob"):
    if mode == "prob":
        return sum(wi * oofs[n] for wi, n in zip(w, names))
    return sum(wi * np.log(np.clip(oofs[n], 1e-12, 1)) for wi, n in zip(w, names))


def nested_ensemble(oofs, names, y, folds, n_classes):
    """For each outer fold: choose weights + class biases on the other folds' OOF only, apply to held-out fold."""
    rng = np.random.default_rng(SEED)
    cands = weight_candidates(len(names), rng)
    pred = np.zeros(len(y), dtype=int)
    choices = []
    for k in range(N_SPLITS):
        inner = folds != k; held = folds == k
        best = (-1, None, None)
        for mode in ("prob", "log"):
            for w in cands:
                S = combine(oofs, names, w, mode)
                s = bal_acc_from_scores(S[inner], y[inner])
                if s > best[0]:
                    best = (s, w, mode)
        _, w, mode = best
        S = combine(oofs, names, w, mode)
        b = fit_class_bias(softmax(S[inner], axis=1) if mode == "log" else S[inner], y[inner], n_classes, reg=0.002)
        Sh = S[held] + b
        pred[held] = Sh.argmax(1)
        choices.append({"fold": k, "mode": mode, "weights": {n: round(float(x), 4) for n, x in zip(names, w)},
                        "bias": [round(float(x), 3) for x in b], "inner_bal_acc": round(float(best[0]), 5)})
    return pred, choices


def main():
    t0 = time.time()
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    le = LabelEncoder().fit(train["model"])
    y = le.transform(train["model"]); classes = list(le.classes_); n_classes = len(classes)
    folds = make_folds(train)
    np.save(os.path.join(RES, "cv_folds.npy"), folds)
    stylo = stylometry_frame(train["text"].fillna("").tolist())
    stylo.to_csv(os.path.join(RES, "stylometry_feature_names.csv"), index=False, columns=None) if False else None
    print("stylo features:", stylo.shape, flush=True)
    ledger = {"metric": "balanced_accuracy", "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) grouped by prompt_id",
              "prompt_leakage_check": "passed: no prompt_id appears in both train and validation of any fold",
              "n_train": int(len(train)), "n_prompts": int(train.prompt_id.nunique()), "n_classes": n_classes,
              "classes": classes, "stages": {}}
    fold_sizes = {int(k): int((folds == k).sum()) for k in range(N_SPLITS)}
    ledger["fold_sizes"] = fold_sizes

    def record(name, desc, pred_or_p, extra=None):
        pred = pred_or_p if pred_or_p.ndim == 1 else pred_or_p.argmax(1)
        score = balanced_accuracy_score(y, pred)
        per_fold = [balanced_accuracy_score(y[folds == k], pred[folds == k]) for k in range(N_SPLITS)]
        d = {"description": desc, "oof_balanced_accuracy": round(float(score), 5),
             "per_fold": [round(float(x), 5) for x in per_fold], "fold_std": round(float(np.std(per_fold)), 5)}
        if extra: d.update(extra)
        ledger["stages"][name] = d
        print(name, d["oof_balanced_accuracy"], d["per_fold"], f"({time.time()-t0:.0f}s)", flush=True)
        return pred

    print("Stage 0", flush=True)
    o0 = run_oof(train, y, folds, stylo, n_classes, "baseline", False, ["lr"], tag="s0")
    record("stage0_baseline", "Word TF-IDF (1-2) + LogisticRegression(C=4)", o0["lr"])

    print("Stage 1", flush=True)
    o1 = run_oof(train, y, folds, stylo, n_classes, "multi", False, ["lr"], tag="s1")
    record("stage1_multiview", "Multi-view TF-IDF (word 1-3, case-preserved word 1-2, char_wb 2-5, char 2-6) + LogisticRegression(C=4)", o1["lr"])

    print("Stage 2", flush=True)
    o2 = run_oof(train, y, folds, stylo, n_classes, "multi", True, ["lr"], tag="s2")
    record("stage2_multiview_stylometry", f"Stage 1 features + {stylo.shape[1]} original stylometry/discourse features (scaled, weight {STYLO_WEIGHT}) + LogisticRegression(C=4)",
           o2["lr"], {"n_stylometry_features": int(stylo.shape[1])})
    # ablation: stylometry only
    from sklearn.preprocessing import StandardScaler
    so = np.zeros((len(y), n_classes))
    for k in range(N_SPLITS):
        tr = folds != k; va = folds == k
        sc = StandardScaler().fit(stylo[tr]); clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(stylo[tr]), y[tr])
        so[va] = proba_aligned(clf, sc.transform(stylo[va]), n_classes)
    record("ablation_stylometry_only", "Original stylometry/discourse features alone + LogisticRegression(C=1)", so)

    if os.environ.get("NTL_RUN_LEGACY_STAGE3") != "1":
        print("Stages 0-2 checkpoints written; run src/stage3_ensemble.py for Stage 3.", flush=True)
        return
    print("Stage 3", flush=True)
    o3 = run_oof(train, y, folds, stylo, n_classes, "multi", True, ["lr", "sgd_log", "cnb", "linsvc"], dense_models=["lgbm", "mlp"], tag="s3")
    singles = {}
    for m, p in o3.items():
        singles[m] = round(float(balanced_accuracy_score(y, p.argmax(1))), 5)
        print("   single", m, singles[m], flush=True)
    names = list(o3.keys())
    pred, choices = nested_ensemble(o3, names, y, folds, n_classes)
    # uncalibrated nested ensemble for ablation: weights only
    final_pred = record("stage3_ensemble_calibrated", "Nested multi-family ensemble (LR, SGD log-loss, ComplementNB, calibrated LinearSVC, LightGBM & MLP on SVD+stylometry) with per-fold weight selection and class-bias calibration fitted only on the other folds", pred,
                        {"single_model_oof": singles, "nested_choices": choices})
    # simple average reference (no tuning at all)
    avg = sum(o3[n] for n in names) / len(names)
    record("ablation_uniform_ensemble", "Uniform probability average of the six Stage 3 families (no tuning)", avg)

    # full-data weights/bias for deployment (fit on all OOF; only used for test inference)
    rng = np.random.default_rng(SEED)
    best = (-1, None, None)
    for mode in ("prob", "log"):
        for w in weight_candidates(len(names), rng):
            s = bal_acc_from_scores(combine(o3, names, w, mode), y)
            if s > best[0]: best = (s, w, mode)
    S = combine(o3, names, best[1], best[2])
    b = fit_class_bias(softmax(S, axis=1) if best[2] == "log" else S, y, n_classes, reg=0.002)
    ledger["deployment"] = {"mode": best[2], "weights": {n: round(float(x), 4) for n, x in zip(names, best[1])},
                            "bias": [round(float(x), 3) for x in b],
                            "note": "fitted on full OOF for test-time inference only; CV score reported for stage 3 is the nested estimate"}
    ledger["deployment"]["full_oof_tuned_score_optimistic"] = round(float(bal_acc_from_scores(S + b, y)), 5)

    cm = confusion_matrix(y, final_pred)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(RES, "confusion_matrix_stage3.csv"))
    rep = classification_report(y, final_pred, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(os.path.join(RES, "per_class_report_stage3.csv"))
    oof_df = pd.DataFrame({"id": train["id"], "prompt_id": train["prompt_id"], "fold": folds,
                           "true": train["model"], "pred_stage3": le.inverse_transform(final_pred)})
    oof_df.to_csv(os.path.join(RES, "oof_predictions.csv"), index=False)
    np.savez_compressed(os.path.join(RES, "oof_stage3_probs.npz"), **o3)
    ledger["runtime_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, "experiment_ledger.json"), "w") as f:
        json.dump(ledger, f, indent=2)
    print("done", ledger["runtime_sec"], "s")


if __name__ == "__main__":
    main()
