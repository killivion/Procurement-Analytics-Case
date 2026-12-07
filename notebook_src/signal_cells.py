# %% [markdown]
# ### 4.1 Modelling choices
#
# The framing from 2.0 holds (score at creation, only data known then, time split, € as the
# measure of success). On top of it:
# - **Validation:** all choices – features, model, threshold – are made inside the training period
#   with an expanding-window cross-validation (4.4); the test period is scored once (4.7).
# - **Metric:** ≈ 16 % of POs are risky, so accuracy is meaningless. Models are ranked by
#   **PR-AUC** (ranking quality on the rare class) and recall in the top 20 %; the alarm threshold
#   follows from € net value within the buyers' capacity (4.6), not from probability 0.5.
# - **Models:** two **baselines** a model must beat – the supplier `risk_score` the customer
#   already has, and the supplier's problem history; an **L1 logistic regression** (sparse,
#   explainable, robust with ≈ 500 risky training POs); **gradient boosting** as a non-linear
#   challenger that can find interactions.

# %% [markdown]
# ### 4.2 Feature candidates, screening and pre-selection (decision E13, training data only)
#
# Every candidate feature is built once and screened **on the training period only**.
#
# **Candidates (all known at `bedat`):**
# - *EKKO / LFA1 columns* as they are, plus `supplier_group`: the 200 supplier numbers share
#   20 names, which are 10 company groups in a German and an English variant.
# - *EKPO aggregates* per PO: counts, quantity, value (decision E9, assumption A11), lead time.
# - *Text template slots*: order type, material category and language, extracted from the
#   templates with fixed DE/EN dictionaries.
# - *Supplier history*, computed **time-correctly**: for a PO created on day `t`, only POs created
#   and events that happened **before day `t`** count – a problem that surfaces after `t`, even
#   for an older PO, is invisible, exactly as in production. Rates are shrunk towards the overall
#   rate for suppliers with little history (prior strength M = 10 POs).
#
# Not candidates: IDs (`ebeln`, `lifnr`, `matnr` – almost one material number per item), `name1`
# (same information as `supplier_group`), anything from the PO's own events (label source).
#
# **Screening (one row per feature):** `auc` = ROC-AUC of the feature alone, direction-free
# (0.5 = no signal; categoricals target-encoded out-of-fold); `p_value` = chi² or Mann-Whitney U
# test; `effect` = risky share at the low vs. high end; `corr_group` = features linked by
# |Spearman ρ| ≥ 0.7, of which one is enough.
#
# *Why ROC-AUC here (and PR-AUC for models):* for screening single features, ROC-AUC is the
# probability that a random risky PO has a higher value than a random non-risky one. It needs no
# threshold, works for any scale and has a fixed "no signal" point (0.5) that does not depend on the
# 16 % base rate, so features are comparable on one scale. Models are compared on PR-AUC (4.4–4.5),
# which focuses on the top of the ranking, where the check list lives.
#
# *Reading `effect`:* the training POs are split into five equal groups by the feature's value.
# E.g. `risk_score` "8 % (lowest 20%) → 28 % (highest 20%)" means: of the 20 % of POs with the
# lowest risk score, 8 % turned risky; of the 20 % with the highest, 28 % did – 3.5× as many.
# For categories it shows the lowest and highest risky share among categories with ≥ 30 POs.
#
# **Pre-selection rule:** (1) drop features without signal (p ≥ 0.05 or AUC < 0.52); (2) keep one
# feature per correlated group – the one most self-explanatory to a business reader (`po_value`,
# `lead_time_mean`, `sup_severe_events_90d`); (3) drop `release_indicator` in any case (approval
# may be set after creation – a timing leak). Related features below the |ρ| 0.7 bar stay
# separate (e.g. `lead_time_mean` and `lead_time_min`, the history rates per problem type). `has_risk_note` is not a feature (E12). The final
# selection *within* this set happens inside the cross-validation (L1 regularisation, 4.5).

# %%
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

HEADER_TYPES = {
    "standard": ["standardbestellung", "standard po"], "long_term": ["langfristige bestellung", "long-term order"],
    "follow_up": ["nachbestellung", "follow-up order"], "correction": ["korrektur der vorherigen bestellung", "updated order"],
    "frame_release": ["rahmenbestellung", "release from frame contract"], "call_off": ["call-off", "call-off order"],
    "urgent": ["eilbestellung", "urgent order"], "production_critical": ["produktionsrelevante bestellung", "production critical order"],
    "new_replacement": ["neue bestellung", "replacement order"], "generic": ["bestellung", "purchase order"],
}
ITEM_TYPES = {
    "planned": ["planlieferung", "planned delivery"], "regular": ["regellieferung", "regular delivery"],
    "follow_up": ["nachlieferung", "follow-up delivery"], "standard": ["standardlieferung", "standard delivery"],
    "express": ["eilversand", "express shipment"], "partial": ["teillieferung", "partial shipment"],
}
HEADER_MATERIALS = {  # order matters: "engine spare parts" before "spare parts"
    "engine_spares": ["motorersatzteile", "engine spare parts"], "spare_parts": ["ersatzteile", "spare parts"],
    "sheet_metal": ["blechteile", "sheet metal"], "seals": ["dichtungen", "seals"], "stock": ["lagerware", "stock material"],
    "hydraulics": ["hydraulikkomponenten", "hydraulic components"], "conveyor": ["fördertechnik", "conveyor"],
    "mechanical": ["mechanische komponenten", "mechanical components"], "custom_made": ["sonderanfertigung", "custom-made"],
    "lubricants": ["schmierstoffe", "lubricants"], "packaging": ["verpackungsmaterial", "packaging material"],
    "plastics": ["kunststoffkomponenten", "plastic components"], "series_parts": ["serienteile", "series parts"],
    "electronics": ["elektronikbaugruppen", "electronic assemblies"], "tools": ["werkzeuge und spannmittel", "tools and clamping"],
}
ITEM_MATERIALS = {
    "turned": ["drehteil", "turned parts"], "milled": ["fräst", "milled parts"], "fasteners": ["befestigungselement", "fasteners"],
    "cables": ["kabelsätz", "cable harness"], "stock": ["lagerware", "stock items"], "packaging": ["verpackungseinheit", "packaging units"],
    "pumps": ["pumpenkomponent", "pump components"], "filters": ["filterelement", "filter elements"],
    "control_units": ["steuerungseinheit", "control units"], "sensors": ["sensorik", "sensor components"],
    "seal_rings": ["dichtungsring", "seal rings"], "small_material": ["kleinmaterial", "small material"],
    "hoses": ["hydraulikschl", "hydraulic hoses"], "cast": ["gussteil", "cast parts"],
}
TEMPLATE = r"^(.*?) (?:von|of|for|für|aus) "

def order_type(s, mapping):
    """Map the template's leading phrase (DE or EN) to a canonical order/delivery type."""
    lookup = {phrase: key for key, phrases in mapping.items() for phrase in phrases}
    return first_sentence(s).str.extract(TEMPLATE)[0].str.lower().map(lookup).fillna("unknown")

def material(s, mapping):
    low = first_sentence(s).str.lower()
    out = pd.Series("unknown", index=s.index)
    for key, phrases in reversed(list(mapping.items())):  # first dict entry wins
        out[low.str.contains("|".join(map(re.escape, phrases)))] = key
    return out

DE_LEADS = {p for k in HEADER_TYPES.values() for p in k[:1]} | {"call-off"}

# %%
feat = df_po[["ebeln", "lifnr", "bedat", "is_train", "po_risk_label", "bsart", "bukrs", "release_indicator",
           "country", "risk_score", "n_items", "total_qty", "po_value", "lead_time_min", "lead_time_mean",
           "has_risk_note"]].copy()
feat["supplier_group"] = df_po.name1.str.split().str[0]
items = ekpo[ekpo.ebeln.isin(feat.ebeln)].copy()
items["delivery_type"] = order_type(items.item_text, ITEM_TYPES)
items["item_material"] = material(items.item_text, ITEM_MATERIALS)
by_po = items.groupby("ebeln")
feat["max_item_value"] = feat.ebeln.map(by_po.item_value.max())
feat["value_per_item"] = feat.po_value / feat.n_items
feat["lead_time_spread"] = feat.ebeln.map(by_po.lead_time_days.max() - by_po.lead_time_days.min())
feat["share_express_items"] = feat.ebeln.map(by_po.delivery_type.apply(lambda s: (s == "express").mean()))
feat["share_partial_items"] = feat.ebeln.map(by_po.delivery_type.apply(lambda s: (s == "partial").mean()))
feat["item_delivery_main"] = feat.ebeln.map(by_po.delivery_type.agg(lambda s: s.mode().iloc[0]))
feat["item_material_main"] = feat.ebeln.map(by_po.item_material.agg(lambda s: s.mode().iloc[0]))
hdr = ekko.set_index("ebeln").header_text.reindex(feat.ebeln)
feat["header_order_type"] = order_type(hdr, HEADER_TYPES).values
feat["header_material"] = material(hdr, HEADER_MATERIALS).values
lead = first_sentence(hdr).str.extract(TEMPLATE)[0].str.lower()
feat["text_lang_de"] = lead.isin(DE_LEADS).values

# %%
# time-correct supplier history: count the dated records of the same key (supplier, group,
# supplier × company code) strictly before the PO's creation day, optionally within a window
def count_before(po_keys, po_t, rec_keys, rec_t, window_days=None):
    recs = pd.DataFrame({"k": rec_keys, "t": rec_t}).sort_values("t")
    times = {k: g.t.values for k, g in recs.groupby("k")}
    n = np.zeros(len(po_t))
    last = np.full(len(po_t), np.datetime64("NaT", "ns"))
    for i, (k, t) in enumerate(zip(po_keys, po_t)):
        arr = times.get(k)
        if arr is None:
            continue
        hi = np.searchsorted(arr, t, "left")  # strictly before day t (bedat is midnight)
        lo = np.searchsorted(arr, t - np.timedelta64(window_days, "D"), "left") if window_days else 0
        n[i] = hi - lo
        if hi > 0:
            last[i] = arr[hi - 1]
    return n, last

M = 10  # shrinkage strength in "pseudo-POs"
p0 = feat.loc[feat.is_train, "po_risk_label"].mean()
t_po = feat.bedat.values
severe = events[events.is_problem & (events.severity >= RISK_THRESHOLD)].merge(
    feat[["ebeln", "lifnr", "bukrs", "supplier_group"]], on="ebeln")
first_severe = severe.sort_values("event_ts").drop_duplicates("ebeln")  # when a PO became *known* risky

def shrunk_rate(key_po, key_hist_po, key_known):
    n_prior, _ = count_before(key_po, t_po, key_hist_po, t_po)
    n_known, _ = count_before(key_po, t_po, key_known, first_severe.event_ts.values)
    return (n_known + M * p0) / (n_prior + M), n_prior

feat["sup_risk_rate_hist"], feat["sup_n_prior_pos"] = shrunk_rate(feat.lifnr, feat.lifnr, first_severe.lifnr)
feat["group_risk_rate_hist"], _ = shrunk_rate(feat.supplier_group, feat.supplier_group, first_severe.supplier_group)
pair = feat.lifnr + "|" + feat.bukrs
feat["sup_bukrs_risk_rate_hist"], _ = shrunk_rate(pair, pair, first_severe.lifnr + "|" + first_severe.bukrs)
for etype, name in [("LATE_DELIVERY", "late"), ("QUALITY_ISSUE", "quality"), ("VENDOR_NOT_RESPONDING", "noresp")]:
    ev = severe[severe.event_type == etype]
    n_ev, _ = count_before(feat.lifnr, t_po, ev.lifnr, ev.event_ts.values)
    base = len(ev[ev.ebeln.isin(feat.loc[feat.is_train, "ebeln"])]) / feat.is_train.sum()
    feat[f"sup_{name}_rate_hist"] = (n_ev + M * base) / (feat.sup_n_prior_pos + M)
feat["sup_severe_events_90d"], last_sev = count_before(feat.lifnr, t_po, severe.lifnr, severe.event_ts.values, 90)
feat["sup_days_since_severe"] = ((t_po - last_sev) / np.timedelta64(1, "D"))
feat["sup_days_since_severe"] = feat.sup_days_since_severe.fillna(365).clip(upper=365)  # none seen → cap
feat["sup_workload_30d"], _ = count_before(feat.lifnr, t_po, feat.lifnr, t_po, 30)
# lead time relative to the supplier's earlier POs (median of POs created before day t)
prior_lt = []
for k, t, lt in zip(feat.lifnr, t_po, feat.lead_time_mean):
    prev = feat.loc[(feat.lifnr == k) & (feat.bedat.values < t), "lead_time_mean"]
    prior_lt.append(lt / prev.median() if len(prev) else 1.0)
feat["lead_time_rel_supplier"] = prior_lt

# %%
FEATURES = {  # name: (source, kind, short explanation)
    "has_risk_note": ("text", "bin", "PO text contains one of the risk-note phrases (keyword baseline, E12)"),
    "risk_score": ("LFA1", "num", "Supplier risk attribute 1–5 from master data (origin unknown, E8)"),
    "supplier_group": ("LFA1 name1", "cat", "Company group of the supplier (10 groups, DE/EN name variants merged)"),
    "country": ("LFA1", "cat", "Supplier country (8)"),
    "bsart": ("EKKO", "cat", "Document type NB / FO / ZNB (named in the briefing)"),
    "bukrs": ("EKKO", "cat", "Our buying company code (5)"),
    "release_indicator": ("EKKO", "bin", "PO approved; timing doubtful – may be set after creation"),
    "n_items": ("EKPO", "num", "Number of item lines in the PO"),
    "total_qty": ("EKPO", "num", "Sum of ordered quantity over all items"),
    "po_value": ("EKPO", "num", "PO value = Σ quantity × price (decision E9, assumption A11)"),
    "max_item_value": ("EKPO", "num", "Value of the most expensive item"),
    "value_per_item": ("EKPO", "num", "PO value / number of items"),
    "lead_time_min": ("EKPO", "num", "Shortest requested lead time (eindt − bedat) in days"),
    "lead_time_mean": ("EKPO", "num", "Average requested lead time in days"),
    "lead_time_spread": ("EKPO", "num", "Longest minus shortest item lead time"),
    "lead_time_rel_supplier": ("EKPO + history", "num", "Lead time / supplier's median on earlier POs (<1 = tighter than usual)"),
    "header_order_type": ("text", "cat", "Order type from the header template (standard, urgent, call-off …)"),
    "header_material": ("text", "cat", "Material category named in the header (15)"),
    "item_delivery_main": ("text", "cat", "Most frequent item delivery type (express, partial, planned …)"),
    "share_express_items": ("text", "num", "Share of items shipped express / Eilversand"),
    "share_partial_items": ("text", "num", "Share of items that are partial deliveries"),
    "item_material_main": ("text", "cat", "Most frequent item material category (14)"),
    "text_lang_de": ("text", "bin", "Header written in German"),
    "sup_n_prior_pos": ("history", "num", "Supplier's POs created before this one (experience)"),
    "sup_risk_rate_hist": ("history", "num", "Supplier's share of earlier POs already known to be risky (shrunk)"),
    "sup_late_rate_hist": ("history", "num", "Severe late deliveries per earlier PO of the supplier (shrunk)"),
    "sup_quality_rate_hist": ("history", "num", "Severe quality issues per earlier PO of the supplier (shrunk)"),
    "sup_noresp_rate_hist": ("history", "num", "Severe 'vendor not responding' per earlier PO (shrunk)"),
    "sup_severe_events_90d": ("history", "num", "Severe problem events of the supplier in the last 90 days"),
    "sup_days_since_severe": ("history", "num", "Days since the supplier's last severe problem (cap 365)"),
    "sup_workload_30d": ("history", "num", "POs sent to this supplier in the last 30 days (capacity load)"),
    "group_risk_rate_hist": ("history", "num", "Same as sup_risk_rate_hist for the whole company group"),
    "sup_bukrs_risk_rate_hist": ("history", "num", "Risk history of this supplier with this company code"),
}

tr = feat[feat.is_train].reset_index(drop=True)
y = tr.po_risk_label.values
half1 = (tr.bedat < "2024-07-01").values

def encoded(col, mask=None):
    """Numeric view of a feature: raw for num/bin, out-of-fold target encoding for categoricals."""
    m = np.ones(len(tr), bool) if mask is None else mask
    x = tr.loc[m, col]
    if FEATURES[col][1] == "cat":
        te = TargetEncoder(target_type="binary", random_state=0)
        return te.fit_transform(x.astype(str).to_frame(), y[m]).ravel()
    return x.astype(float).values

def signed_auc(col, mask=None):
    m = np.ones(len(tr), bool) if mask is None else mask
    return roc_auc_score(y[m], encoded(col, m))

rows = []
for col, (src, kind, expl) in FEATURES.items():
    x = tr[col]
    auc = signed_auc(col)
    flip = kind != "cat" and auc < 0.5  # direction-free; categorical encoding is already oriented
    a1, a2 = signed_auc(col, half1), signed_auc(col, ~half1)
    if flip:
        auc, a1, a2 = 1 - auc, 1 - a1, 1 - a2
    if kind == "num":
        p = mannwhitneyu(x[y == 1], x[y == 0]).pvalue
        q = pd.qcut(x.rank(method="first"), 5, labels=False)
        r = tr.groupby(q).po_risk_label.mean()
        effect = f"{r.iloc[0]:.0%} (lowest 20%) → {r.iloc[-1]:.0%} (highest 20%)"
    else:
        p = chi2_contingency(pd.crosstab(x.astype(str), y))[1]
        r = tr.groupby(x.astype(str)).po_risk_label.agg(["mean", "size"]).query("size >= 30")["mean"]
        effect = f"{r.min():.0%} ({r.idxmin()}) → {r.max():.0%} ({r.idxmax()})"
    rows.append(dict(feature=col, source=src, kind=kind, explanation=expl, auc=auc, p_value=p,
                     effect=effect, auc_h1=a1, auc_h2=a2, direction="−" if flip else "+"))
signals = pd.DataFrame(rows)

# redundancy: Spearman correlation between the numeric views (categoricals target-encoded)
enc = pd.DataFrame({c: encoded(c) for c in FEATURES})
rho = enc.corr(method="spearman").fillna(0)
Z = linkage(squareform(1 - rho.abs().values, checks=False), "single")  # any pair |ρ| ≥ 0.7 links
cluster = pd.Series(fcluster(Z, t=0.3, criterion="distance"), index=rho.index)
sizes = cluster.map(cluster.value_counts())
signals["corr_group"] = signals.feature.map(cluster.where(sizes > 1).rank(method="dense")).map(
    lambda g: f"G{int(g)}" if pd.notna(g) else "–")
partner = rho.abs().where(~np.eye(len(rho), dtype=bool)).idxmax()
signals["most_correlated_with"] = signals.feature.map(lambda c: f"{partner[c]} (ρ={rho.loc[c, partner[c]]:+.2f})")
signals = signals.sort_values("auc", ascending=False).reset_index(drop=True)
signals.to_csv(RES_DIR / "feature_signals.csv", index=False)

pairs = rho.where(np.triu(np.ones(rho.shape, bool), 1)).stack().rename("spearman").reset_index()
pairs = pairs[pairs.spearman.abs() >= 0.5].sort_values("spearman", key=abs, ascending=False)
pairs.to_csv(RES_DIR / "feature_corr_pairs.csv", index=False)


GROUP_PICK = {"po_value", "lead_time_mean", "sup_severe_events_90d"}
sig = signals.set_index("feature")
no_signal = sig.index[(sig.p_value >= 0.05) | (sig.auc < 0.52)].tolist()
grouped = sig.index[sig.corr_group != "–"]
group_drop = [f for f in grouped if f not in GROUP_PICK and f not in no_signal]
keep_groups = sig.loc[list(GROUP_PICK), "corr_group"]
assert keep_groups.is_unique and set(keep_groups) <= set(sig.loc[grouped, "corr_group"])
SELECTED = [f for f in sig.index if f not in no_signal + group_drop + ["release_indicator", "has_risk_note"]]
selection = sig.assign(decision=np.select(
    [sig.index.isin(SELECTED), sig.index == "has_risk_note", sig.index.isin(no_signal), sig.index.isin(group_drop)],
    ["keep", "reference only (E12)", "drop: no signal", "drop: correlated"], "drop"))
selection.reset_index()[["feature", "corr_group", "auc", "p_value", "decision"]].to_csv(RES_DIR / "feature_selection.csv", index=False)
with pd.option_context("display.max_colwidth", 80):
    display(selection[["explanation", "auc", "p_value", "effect", "corr_group", "decision"]]
            .style.format({"auc": "{:.3f}", "p_value": "{:.1e}"})
            .background_gradient(subset=["auc"], cmap="Greens", vmin=0.5, vmax=1.0))
print(f"Selected {len(SELECTED)} structured features:", ", ".join(SELECTED))

# %% [markdown]
# **Reading the table.** Apart from the risk notes (excluded, E12), `risk_score` leads clearly.
# Next come the size of the PO (lead-time spread, number of items, quantity, value – one correlated
# group) and the supplier's history; header fields and most text attributes are close to AUC 0.5. The ranking is univariate: weak features can still help in combination, and
# features in one `corr_group` share their signal.
#
# *What moves together* (`results/feature_corr_pairs.csv`): `n_items` is the size of the PO – it
# rises with total quantity (ρ = 0.85), PO value (0.73) and the spread of item lead times (0.72);
# more lines mean more chances for one to go wrong. `lead_time_mean` is mainly tied to the lead time
# relative to the supplier's usual one (0.86) and to the shortest item lead time (0.64); with size and
# supplier risk |ρ| < 0.5 – its weak signal (11 % → 16 %) is separate from the size group.
