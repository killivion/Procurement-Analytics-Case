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
