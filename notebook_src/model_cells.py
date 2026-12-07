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

def make_features(text="emb", n_text=10):
    """Preprocessor: text = 'emb' (sentence embeddings), 'tfidf' or None (structured only)."""
    parts = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
             ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                   sparse_output=False), CAT)]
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
