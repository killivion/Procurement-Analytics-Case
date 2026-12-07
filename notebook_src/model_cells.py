# %% [markdown]
# ### 4.1 Model input: features and preprocessing
#
# **Features** (all known when the PO is created):
# - the 12 structured features pre-selected in 2.6 (`SELECTED`): supplier `risk_score`, the
#   supplier's time-correct problem history, order value, lead time, country, supplier group;
# - the template text, either as sentence-embedding components (main variant) or TF-IDF
#   components (comparison variant).
#
# **Preprocessing** is a scikit-learn `ColumnTransformer`, so it is fitted on the training fold only:
# - numerical: median imputation + standardisation (the scale matters for the regularised logit);
# - categorical (`country`, `supplier_group`): one-hot, categories with < 20 training POs pooled
#   into one "infrequent" column, unseen categories ignored;
# - text: PCA on the 768 embedding dimensions (or TF-IDF → truncated SVD), then standardised.
#   The number of text components is a hyperparameter chosen in the time-series CV (4.2).

# %%
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT = [c for c in SELECTED if not pd.api.types.is_numeric_dtype(feat[c])]
NUM = [c for c in SELECTED if c not in CAT]
data = pd.concat([feat[["ebeln", "bedat", "is_train", "po_risk_label", *SELECTED]].reset_index(drop=True),
                  texts[["po_text"]], pd.DataFrame(EMB, columns=EMB_COLS)], axis=1)
assert (data.ebeln.values == texts.ebeln.values).all()

def make_features(text="emb", n_text=10, num=None, cat=None):
    """Preprocessor: text = 'emb' (sentence embeddings), 'tfidf' or None (structured only).
    `num` / `cat` override the structured columns (baselines, ablations)."""
    num = NUM if num is None else num
    cat = CAT if cat is None else cat
    parts = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                           sparse_output=False), cat))
    if text == "emb":
        parts.append(("text", make_pipeline(PCA(n_text, random_state=SEED), StandardScaler()), EMB_COLS))
    elif text == "tfidf":
        parts.append(("text", make_pipeline(TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True),
                                            TruncatedSVD(n_text, random_state=SEED), StandardScaler()), "po_text"))
    return ColumnTransformer(parts, verbose_feature_names_out=False)

train_df, test_df = data[data.is_train], data[~data.is_train]
print(f"train {len(train_df):,} POs ({train_df.po_risk_label.mean():.1%} risky), "
      f"test {len(test_df):,} POs ({test_df.po_risk_label.mean():.1%} risky)")
print("numerical:", NUM)
print("categorical:", {c: train_df[c].nunique() for c in CAT})
print("missing values (train):", train_df[NUM].isna().sum()[lambda s: s > 0].to_dict())
for variant in ["emb", "tfidf", None]:
    Xt = make_features(variant).fit_transform(train_df)
    print(f"text={variant!s:5}: {Xt.shape[1]} model columns, NaN after preprocessing: {np.isnan(Xt).sum()}")

# %% [markdown]
# ### 4.2 Time-series cross-validation (decision E4)
#
# All tuning and model selection happens inside the training period (Jan–Nov 2024); the test
# period (Dec 2024 – Mar 2025) is scored once at the end. The CV mirrors deployment: an
# **expanding window** – each fold trains on everything before its validation block and validates
# on the next two months. The last block (Oct–Nov 2024) is also the validation set for the alarm
# threshold (E7).
#
# **Label maturity.** A PO's label is only known once its problem events have arrived – up to
# `LABEL_MATURITY_DAYS` after creation. Training on POs right up to the validation start would use
# outcomes that were not yet known at that time. `gap_days` drops these immature POs from each
# training fold; below we measure how much this matters.

# %%
import warnings

from sklearn.base import clone

# sklearn ≥ 1.8 deprecates `penalty`; we keep it because Colab may ship an older sklearn
warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)
warnings.filterwarnings("ignore", message="Inconsistent values: penalty", category=UserWarning)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

VAL_BLOCKS = [("2024-06-01", "2024-08-01"), ("2024-08-01", "2024-10-01"), ("2024-10-01", "2024-12-01")]
LABEL_MATURITY_DAYS = int(events.loc[events.is_problem, "days_after_po"].max())
train_df = train_df.reset_index(drop=True)

def time_folds(df, gap_days=0):
    """Expanding-window folds: (train index, validation index, label) per validation block."""
    for start, end in VAL_BLOCKS:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        tr = df.index[df.bedat < s - pd.Timedelta(days=gap_days)]
        va = df.index[(df.bedat >= s) & (df.bedat < e)]
        yield tr, va, f"{s:%b}–{(e - pd.Timedelta(days=1)):%b %Y}"

def recall_at_top(y, p, share=0.2):
    """Share of all risky POs found when the top `share` of POs by score are reviewed."""
    top = np.argsort(-p)[: int(np.ceil(share * len(p)))]
    return y[top].sum() / y.sum()

def cv_evaluate(model, df=train_df, gap_days=0):
    """Fit a fresh copy per fold; return per-fold metrics and out-of-fold scores."""
    rows, oof = [], pd.Series(np.nan, index=df.index)
    for tr, va, label in time_folds(df, gap_days):
        m = clone(model).fit(df.loc[tr], df.loc[tr, "po_risk_label"])
        p = m.predict_proba(df.loc[va])[:, 1]
        y = df.loc[va, "po_risk_label"].values
        oof[va] = p
        rows.append({"fold": label, "n_train": len(tr), "n_val": len(va), "risky_val": int(y.sum()),
                     "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
                     "recall_top20": recall_at_top(y, p)})
    return pd.DataFrame(rows), oof

# check: structured-only logit, with and without the label-maturity gap
probe = Pipeline([("prep", make_features(text=None)), ("clf", LogisticRegression(max_iter=2000))])
gap_check = []
for gap in [0, LABEL_MATURITY_DAYS]:
    folds, _ = cv_evaluate(probe, gap_days=gap)
    display(folds.assign(gap_days=gap).round(3))
    gap_check.append({"gap_days": gap, **folds[["pr_auc", "roc_auc", "recall_top20"]].mean().round(3).to_dict()})
gap_check = pd.DataFrame(gap_check)
gap_check.to_csv(RES_DIR / "cv_gap_check.csv", index=False)
print(f"label maturity: {LABEL_MATURITY_DAYS} days; train base rate {train_df.po_risk_label.mean():.1%}")
display(gap_check)

# %% [markdown]
# **Decisions (E4 update):** no label-maturity gap (`GAP_DAYS = 0`, effect measured above as
# negligible); the alarm threshold is chosen on the **pooled out-of-fold scores of all three
# validation blocks** (Jun–Nov 2024, ~250 risky POs) instead of Oct–Nov alone (~100), so it is less noisy.
# Example below: confusion matrix of the structured-only probe when the top 20 % of POs are flagged.

# %%
GAP_DAYS = 0
_, oof_probe = cv_evaluate(probe, gap_days=GAP_DAYS)
pooled = oof_probe.notna()
y_oof, p_oof = train_df.loc[pooled, "po_risk_label"].values, oof_probe[pooled].values
flag = p_oof >= np.quantile(p_oof, 0.8)
cm = pd.crosstab(pd.Series(y_oof, name="actual risky"), pd.Series(flag, name="flagged"))
tp, fp, fn, tn = cm.loc[1, True], cm.loc[0, True], cm.loc[1, False], cm.loc[0, False]
probe_cm = pd.DataFrame({"count": [tp, fp, fn, tn],
                         "rate": [tp / (tp + fn), fp / (fp + tn), fn / (tp + fn), tn / (fp + tn)]},
                        index=["true positive", "false positive", "false negative", "true negative"])
probe_cm["share_of_alarms"] = [tp / (tp + fp), fp / (tp + fp), np.nan, np.nan]
probe_cm.to_csv(RES_DIR / "probe_confusion_top20.csv")
display(probe_cm.round(3))

# %% [markdown]
# ### 4.3 Model comparison in the CV (decision E6, E8)
#
# All candidates are scored with the same three expanding-window folds:
# - **Baselines:** `risk_score` alone (the score the customer already has) and the supplier's
#   problem history alone – a model has to beat these to be worth building.
# - **L1 logistic regression** (sparse, explainable) over regularisation strengths and text variants:
#   none, sentence embeddings with 5/10/20 PCA components, TF-IDF with 10 components.
# - **Histogram gradient boosting** (captures non-linear effects and interactions).
# - **Ablation without `risk_score`** (E8: its origin is an assumption – how much does the model rely on it?).
#
# Ranking criterion: mean PR-AUC over the folds (rare class; the € view follows in 4.4).

# %%
from sklearn.ensemble import HistGradientBoostingClassifier

SUP_HIST = [c for c in NUM if c.startswith("sup_")]
NO_RS = [c for c in NUM if c != "risk_score"]

def logit(C=1.0, l1=False):
    return LogisticRegression(C=C, penalty="l1" if l1 else "l2", solver="liblinear", max_iter=2000)

def hgb(depth=3, iters=200):
    return HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.05, max_iter=iters,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)

CANDIDATES = {
    "baseline: risk_score": (dict(text=None, num=["risk_score"], cat=[]), logit()),
    "baseline: supplier history": (dict(text=None, num=SUP_HIST, cat=[]), logit()),
}
TEXT_VARIANTS = {"no text": dict(text=None), "emb-5": dict(text="emb", n_text=5), "emb-10": dict(text="emb", n_text=10),
                 "emb-20": dict(text="emb", n_text=20), "tfidf-10": dict(text="tfidf", n_text=10)}
for tname, tkw in TEXT_VARIANTS.items():
    for C in [0.03, 0.1, 0.3, 1.0]:
        CANDIDATES[f"L1 logit C={C} | {tname}"] = (tkw, logit(C, l1=True))
for tname in ["no text", "emb-10", "tfidf-10"]:
    for depth, iters in [(2, 150), (3, 250)]:
        CANDIDATES[f"HGB depth={depth} | {tname}"] = (TEXT_VARIANTS[tname], hgb(depth, iters))
CANDIDATES["L1 logit C=0.1 | no text, no risk_score"] = (dict(text=None, num=NO_RS), logit(0.1, l1=True))
CANDIDATES["HGB depth=2 | no text, no risk_score"] = (dict(text=None, num=NO_RS), hgb(2, 150))

cv_rows, OOF = [], {}
for name, (fkw, clf) in CANDIDATES.items():
    pipe = Pipeline([("prep", make_features(**fkw)), ("clf", clf)])
    folds, OOF[name] = cv_evaluate(pipe, gap_days=GAP_DAYS)
    pooled = OOF[name].notna()
    cv_rows.append({"model": name, **folds[["pr_auc", "roc_auc", "recall_top20"]].mean().to_dict(),
                    "pr_auc_sd": folds.pr_auc.std(),
                    "pooled_pr_auc": average_precision_score(train_df.loc[pooled, "po_risk_label"], OOF[name][pooled])})
cv_results = pd.DataFrame(cv_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
cv_results.to_csv(RES_DIR / "cv_model_comparison.csv", index=False)
print(f"base rate (random PR-AUC) in validation blocks: {train_df.loc[pooled, 'po_risk_label'].mean():.3f}")
display(cv_results.round(3))

# %% [markdown]
# **Main model (decision E6, 2026-12-07): L1 logistic regression, C = 0.03, structured features +
# TF-IDF text (10 components)** – best mean CV PR-AUC. Its lead over simpler variants and over
# `risk_score` alone is within the fold-to-fold noise; this is reported, not hidden.
#
# ### 4.4 Business value and alarm threshold (decisions E7, E14)
#
# **All values below are assumptions** (PLAN.md §10, A1–A13). The cost of a risky PO is computed
# from its *outcome* events – for evaluation only, never as a feature:
#
# cost = handling hours[max severity] × hourly rate + min(Σ over problem types: value share × severity weight, cap) × PO value
#
# net value = avoidable share × cost of the risky POs that were flagged − number of alarms × cost per alarm
#
# The cost per alarm covers the check (0.5 h, A2) **and** the preventive action (1 h, A12, e.g.
# expediting or a call with the supplier): without the action, the avoided cost would not
# materialise. Buyers can handle at most 20 % of all POs (capacity, A13).
#
# The threshold is the score cut-off that maximises net value on the **pooled out-of-fold scores**
# (Jun–Nov 2024) while staying within the capacity. The test period is used only after this choice.

# %%
BUSINESS_ASSUMPTIONS = {  # all ASSUMPTIONS, see PLAN.md §10
    "hourly_rate_eur": 45.0,                                        # A1
    "review_hours": 0.5,                                            # A2 (check of one alarm)
    "handling_hours": {3: 4, 4: 6, 5: 10},                          # A3
    "value_share": {"LATE_DELIVERY": 0.10, "QUALITY_ISSUE": 0.15,   # A4, A5
                    "VENDOR_NOT_RESPONDING": 0.05},                 # A6
    "severity_weight": {3: 1.0, 4: 1.5, 5: 2.5},                    # A7
    "value_cap": 0.50,                                              # A8
    "avoidable": 0.50, "avoidable_sensitivity": [0.25, 0.50, 0.75], # A9
    "action_hours": 1.0,                                            # A12 preventive action per alarm
    "capacity_share": 0.20,                                         # A13 max share of POs buyers can review
}
BA = BUSINESS_ASSUMPTIONS
ALARM_COST = (BA["review_hours"] + BA["action_hours"]) * BA["hourly_rate_eur"]  # per flagged PO

sev = events[events.is_problem & (events.severity >= RISK_THRESHOLD)]
per_type = sev.groupby(["ebeln", "event_type"]).severity.max().reset_index()
per_type["share"] = per_type.event_type.map(BA["value_share"]) * per_type.severity.map(BA["severity_weight"])
value_share = per_type.groupby("ebeln").share.sum().clip(upper=BA["value_cap"])
handling = per_type.groupby("ebeln").severity.max().map(BA["handling_hours"]) * BA["hourly_rate_eur"]
po_cost = (handling + value_share * data.set_index("ebeln").po_value.reindex(value_share.index)).rename("cost")
data["cost"] = data.ebeln.map(po_cost).fillna(0.0)
assert ((data.cost > 0) == (data.po_risk_label == 1)).all()
train_df["cost"] = train_df.ebeln.map(po_cost).fillna(0.0).values
test_df = data[~data.is_train].reset_index(drop=True)

def net_value(y, cost, flag, avoidable=BA["avoidable"]):
    return avoidable * cost[flag & (y == 1)].sum() - flag.sum() * ALARM_COST

def max_value(y, cost, avoidable=BA["avoidable"]):
    return avoidable * cost[y == 1].sum() - (y == 1).sum() * ALARM_COST

def best_threshold(y, cost, p, max_share=BA["capacity_share"]):
    """Score cut-off that maximises net value, flagging at most `max_share` of POs (capacity, A13)."""
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    grid = grid[[(p >= t).mean() <= max_share for t in grid]]
    values = [net_value(y, cost, p >= t) for t in grid]
    return grid[int(np.argmax(values))], grid, np.array(values)

MAIN = "L1 logit C=0.03 | tfidf-10"
BASE = "baseline: risk_score"
pooled = OOF[MAIN].notna()
y_val, c_val = train_df.loc[pooled, "po_risk_label"].values, train_df.loc[pooled, "cost"].values
THRESHOLDS, curves = {}, {}
for name in [MAIN, BASE]:
    THRESHOLDS[name], grid, vals = best_threshold(y_val, c_val, OOF[name][pooled].values)
    curves[name] = (grid, vals)
    flag = OOF[name][pooled].values >= THRESHOLDS[name]
    print(f"{name:28s} threshold {THRESHOLDS[name]:.3f}: {flag.mean():.0%} of POs flagged, "
          f"net value {net_value(y_val, c_val, flag):,.0f} € "
          f"({net_value(y_val, c_val, flag) / max_value(y_val, c_val):.0%} of max) on Jun–Nov 2024")
print(f"average cost of a risky PO (train): {train_df.loc[train_df.po_risk_label == 1, 'cost'].mean():,.0f} €, "
      f"cost per alarm (check + action): {ALARM_COST:.2f} €; capacity: at most {BA['capacity_share']:.0%} of POs flagged")

# %% [markdown]
# ### 4.5 Final model and one-time test (Dec 2024 – Mar 2025)
#
# The main model and the baseline are refitted on the whole training period and scored once on
# the test period with the thresholds fixed above. Net value is shown for 25 / 50 / 75 % avoidable
# cost (A9).

# %%
FINAL = {}
metric_rows, value_rows = [], []
y_te, c_te = test_df.po_risk_label.values, test_df.cost.values
for name in [MAIN, BASE]:
    fkw, clf = CANDIDATES[name]
    FINAL[name] = Pipeline([("prep", make_features(**fkw)), ("clf", clone(clf))]).fit(train_df, train_df.po_risk_label)
    p = FINAL[name].predict_proba(test_df)[:, 1]
    flag = p >= THRESHOLDS[name]
    tp, fp = int((flag & (y_te == 1)).sum()), int((flag & (y_te == 0)).sum())
    metric_rows.append({"model": name, "pr_auc": average_precision_score(y_te, p), "roc_auc": roc_auc_score(y_te, p),
                        "recall_top20": recall_at_top(y_te, p), "threshold": THRESHOLDS[name],
                        "alarms": int(flag.sum()), "alarm_rate": flag.mean(), "precision": tp / max(flag.sum(), 1),
                        "recall": tp / (y_te == 1).sum(), "true_pos": tp, "false_pos": fp,
                        "false_neg": int(((~flag) & (y_te == 1)).sum())})
    for a in BA["avoidable_sensitivity"]:
        v = net_value(y_te, c_te, flag, a)
        value_rows.append({"model": name, "avoidable": a, "net_value_eur": v, "share_of_max": v / max_value(y_te, c_te, a)})
for a in BA["avoidable_sensitivity"]:  # benchmark: review every PO, no model
    v = net_value(y_te, c_te, np.ones_like(y_te, dtype=bool), a)
    value_rows.append({"model": "benchmark: review all POs (ignores capacity)", "avoidable": a, "net_value_eur": v,
                       "share_of_max": v / max_value(y_te, c_te, a)})
    v = BA["capacity_share"] * (a * c_te[y_te == 1].sum() - len(y_te) * ALARM_COST)  # expected value of a random pick
    value_rows.append({"model": f"benchmark: random {BA['capacity_share']:.0%} of POs", "avoidable": a,
                       "net_value_eur": v, "share_of_max": v / max_value(y_te, c_te, a)})
test_metrics = pd.DataFrame(metric_rows)
test_value = pd.DataFrame(value_rows)
test_metrics.to_csv(RES_DIR / "model_metrics.csv", index=False)
months = (test_df.bedat.max() - test_df.bedat.min()).days / 30.4
business_value = {
    "assumptions": BA, "alarm_cost_eur": ALARM_COST, "main_model": MAIN, "test_months": round(months, 1),
    "test_pos": len(test_df), "test_risky": int(y_te.sum()), "test_total_risk_cost_eur": float(c_te.sum()),
    "net_value": test_value.round(4).to_dict(orient="records"),
}
(RES_DIR / "business_value.json").write_text(json.dumps(business_value, indent=2, default=float))
print(f"Test: {len(test_df):,} POs, {int(y_te.sum())} risky, total risk cost {c_te.sum():,.0f} € (≈ {months:.1f} months)")
display(test_metrics.round(3))
display(test_value.round(3))
