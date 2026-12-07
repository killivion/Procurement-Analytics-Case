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
from sklearn.base import clone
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
