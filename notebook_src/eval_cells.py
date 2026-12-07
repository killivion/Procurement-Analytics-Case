# %% [markdown]
# ### 5.1 Model evaluation
#
# Everything in this section is measured on the **test period (Dec 2024 – Mar 2025)**, which was
# not used for any choice. The alarm list is ranked by expected loss (4.4); the threshold and the
# capacity were fixed on the validation period.
#
# - **How good?** PR-AUC and ROC-AUC (ranking quality), precision/recall at the chosen threshold,
#   and the share of the € at risk the alarms cover.
# - **Which class?** Hit rates for risky vs. non-risky POs, and recall by severity.
# - **Stable?** Spread over the three CV folds and bootstrap confidence intervals on the test.

# %%
rng = np.random.default_rng(SEED)
score_el, p_main, p_base = SCORES_TE[MAIN_EL], P_TE[MAIN], P_TE[BASE]
flag_el = score_el >= THRESHOLDS[MAIN_EL]
sev_te = test_df.ebeln.map(max_sev).fillna(0).astype(int).values

# per class: confusion matrix and rates at the chosen threshold
cm = pd.crosstab(pd.Series(np.where(y_te == 1, "risky", "not risky"), name="actual"),
                 pd.Series(np.where(flag_el, "alarm", "no alarm"), name="model"))
class_rates = pd.DataFrame({
    "POs": [int((y_te == 1).sum()), int((y_te == 0).sum())],
    "flagged": [int((flag_el & (y_te == 1)).sum()), int((flag_el & (y_te == 0)).sum())],
}, index=["risky", "not risky"]).assign(hit_rate=lambda d: d.flagged / d.POs)
display(cm)
display(class_rates.round(3))

by_sev = (pd.DataFrame({"max_severity": sev_te[y_te == 1], "caught": flag_el[y_te == 1], "cost": c_te[y_te == 1]})
          .groupby("max_severity").agg(risky_POs=("caught", "size"), recall=("caught", "mean"),
                                       avg_cost_eur=("cost", "mean")))
display(by_sev.round(2))
cost_recall = c_te[flag_el & (y_te == 1)].sum() / c_te[y_te == 1].sum()
print(f"alarms: {flag_el.sum()} ({flag_el.mean():.0%} of POs), precision {y_te[flag_el].mean():.0%} "
      f"(base rate {y_te.mean():.0%}); risky POs caught {class_rates.hit_rate['risky']:.0%}, "
      f"€ at risk covered {cost_recall:.0%}")

# stability 1: the three CV folds of the main model
fkw, clf = CANDIDATES[MAIN]
folds_main, _ = cv_evaluate(Pipeline([("prep", make_features(**fkw)), ("clf", clone(clf))]))
display(folds_main.round(3))

# stability 2: bootstrap over test POs (95 % intervals)
boot = []
for _ in range(500):
    i = rng.integers(0, len(y_te), len(y_te))
    if y_te[i].sum() == 0:
        continue
    boot.append({"pr_auc_model": average_precision_score(y_te[i], p_main[i]),
                 "pr_auc_risk_score": average_precision_score(y_te[i], p_base[i]),
                 "net_value_eur": net_value(y_te[i], c_te[i], flag_el[i])})
boot = pd.DataFrame(boot).assign(pr_auc_gain=lambda d: d.pr_auc_model - d.pr_auc_risk_score)
ci = boot.quantile([0.025, 0.5, 0.975]).T.set_axis(["low_2.5%", "median", "high_97.5%"], axis=1)
ci["share_above_0"] = (boot > 0).mean()
display(ci.round(3))

# %% [markdown]
# ### 5.2 Business insights: what drives PO risk?
#
# Two complementary views of the final model:
# - **Permutation importance** (test period): shuffle one feature group and measure how much
#   ranking quality (PR-AUC) and net value (€, expected-loss ranking, fixed threshold) drop.
#   Groups keep related features together (e.g. all supplier-history features).
# - **Coefficients** of the L1 logit (standardised inputs): sign and size of each feature's effect;
#   L1 sets unhelpful features to exactly zero.

# %%
GROUPS = {"supplier risk_score": ["risk_score"],
          "supplier problem history": [c for c in NUM if c.startswith("sup_")],
          **{c: [c] for c in NUM if c != "risk_score" and not c.startswith("sup_")},
          **{c: [c] for c in CAT},
          "PO text (template)": ["po_text"]}

def el_net_value(df):
    p = FINAL[MAIN].predict_proba(df)[:, 1]
    flag = p * expected_cost(COST_MODEL, df) >= THRESHOLDS[MAIN_EL]
    return average_precision_score(y_te, p), net_value(y_te, c_te, flag)

ap0, nv0 = el_net_value(test_df)
imp_rows = []
for g, cols in GROUPS.items():
    for _ in range(20):
        shuffled = test_df.copy()
        shuffled[cols] = test_df[cols].values[rng.permutation(len(test_df))]
        ap, nv = el_net_value(shuffled)
        imp_rows.append({"group": g, "pr_auc_drop": ap0 - ap, "net_value_drop_eur": nv0 - nv})
importance = (pd.DataFrame(imp_rows).groupby("group").agg(["mean", "std"])
              .sort_values(("net_value_drop_eur", "mean"), ascending=False))
importance.columns = ["_".join(c) for c in importance.columns]
importance.to_csv(RES_DIR / "driver_importance.csv")
display(importance.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(importance) + 1.4), sharey=True)
order = importance.index[::-1]
for ax, col, title, scale in [(axes[0], "net_value_drop_eur", "net value lost if shuffled (k€)", 1000),
                              (axes[1], "pr_auc_drop", "PR-AUC lost if shuffled", 1)]:
    vals = importance.loc[order, f"{col}_mean"] / scale
    ax.barh(order, vals, color=C_DARK, height=0.6)
    ax.errorbar(vals, order, xerr=importance.loc[order, f"{col}_std"] / scale, fmt="none", ecolor=C_INK2, lw=1)
    ax.axvline(0, color=C_GREY, lw=1)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", visible=False)
fig.suptitle("risk_score decides how likely a problem is; the PO value decides how much € is at stake",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "drivers")

prep, lr = FINAL[MAIN].named_steps["prep"], FINAL[MAIN].named_steps["clf"]
coefs = pd.Series(lr.coef_[0], index=prep.get_feature_names_out(), name="coef")
coefs = coefs[coefs != 0].sort_values(key=abs, ascending=False)
explain = {n: FEATURES[n][2] if n in FEATURES else ("TF-IDF text component" if n.startswith("truncatedsvd") else "one-hot category")
           for n in coefs.index}
coef_table = pd.DataFrame({"coef": coefs, "odds_ratio_per_sd": np.exp(coefs), "meaning": pd.Series(explain)})
coef_table.to_csv(RES_DIR / "model_coefficients.csv")
display(coef_table.round(3))
print(f"{(lr.coef_[0] != 0).sum()} of {lr.coef_.shape[1]} model columns are non-zero")

# words: the top terms of every text component the model kept
text_pipe = prep.named_transformers_["text"]
terms = text_pipe.named_steps["tfidfvectorizer"].get_feature_names_out()
svd = text_pipe.named_steps["truncatedsvd"]
for name in [n for n in coefs.index if n.startswith("truncatedsvd")]:
    comp = svd.components_[int(name.removeprefix("truncatedsvd"))]
    print(f"{name} (coef {coefs[name]:+.3f}): + {', '.join(terms[np.argsort(-comp)[:6]])} | − {', '.join(terms[np.argsort(comp)[:6]])}")
    j = list(prep.get_feature_names_out()).index(name)
    n_items = test_df.ebeln.map(feat.set_index("ebeln").n_items).values
    print(f"   correlation with the number of items (test): {np.corrcoef(prep.transform(test_df)[:, j], n_items)[0, 1]:+.2f}")

# %%
# the drivers in business terms: risk rate in the training period (n = number of POs)
def rate_table(col, bins=None):
    key = pd.qcut(train_df[col], bins, duplicates="drop") if bins else train_df[col]
    return train_df.groupby(key, observed=True).po_risk_label.agg(risk_rate="mean", n="size").round(3)

for col, bins in [("risk_score", None), ("country", None), ("supplier_group", None), ("po_value", 5)]:
    print(f"— risk rate by {col}" + (" (quintiles)" if bins else ""))
    display(rate_table(col, bins).T)

# %% [markdown]
# ### 5.3 How a procurement team would use it
#
# **A weekly "POs to check" list**, not a black-box score. Every new PO is scored at creation; the list
# is sorted by expected loss (risk × € at stake) and cut at the review capacity. Each line shows
# *why* the PO is on the list (the features that push its score up the most), so the buyer knows
# what to check: a supplier with recent severe problems → call and confirm the date; a supplier
# with quality history → plan an incoming inspection.
#
# Example: the top of the list in the first test week (outcome shown for illustration only – it is
# not known when the list is produced).

# %%
X_te = prep.transform(test_df)
contrib = pd.DataFrame(X_te * lr.coef_[0], columns=prep.get_feature_names_out())
contrib = contrib.loc[:, (lr.coef_[0] != 0)]

REASON_LABELS = {"risk_score": "high supplier risk_score", "lead_time_mean": "long lead time",
                 "sup_quality_rate_hist": "supplier quality history", "sup_bukrs_risk_rate_hist": "supplier history in this company code",
                 "truncatedsvd0": "text pattern"}

def reasons(i, k=3):
    top = contrib.iloc[i].sort_values(ascending=False).head(k)
    return ", ".join(REASON_LABELS.get(n, n) for n, v in top.items() if v > 0)

week = test_df.bedat < test_df.bedat.min() + pd.Timedelta(days=7)
alarm_list = (pd.DataFrame({"ebeln": test_df.ebeln, "created": test_df.bedat.dt.date,
                            "supplier_group": test_df.supplier_group, "country": test_df.country,
                            "po_value_eur": test_df.po_value.round(0), "risk_prob": p_main.round(2),
                            "expected_loss_eur": score_el.round(0), "alarm": flag_el,
                            "outcome_risky": y_te.astype(bool)})
              [week.values].sort_values("expected_loss_eur", ascending=False).head(10))
alarm_list["why"] = [reasons(i) for i in alarm_list.index]
print(f"first test week: {week.sum()} new POs, {flag_el[week.values].sum()} alarms")
display(alarm_list)

# %% [markdown]
# ### 5.4 Conclusions
#
# **Performance.** The model ranks risky POs about twice as well as chance (alarm precision vs.
# base rate) and modestly better than the supplier `risk_score` the customer already has (the
# PR-AUC gain is small but its bootstrap interval stays above zero). It does *not* separate risky
# from non-risky POs sharply: most alarms are false alarms, and most risky POs are missed. What
# turns this into a business case is ranking by *expected loss* (risk × € at stake): the alarms
# cover a larger share of the € at risk than of the risky POs. Fold-to-fold and bootstrap spreads
# are wide (only a few hundred risky POs per period), so the numbers are ranges, not points.
#
# **Drivers.** How *likely* a problem is comes mainly from the supplier's `risk_score`; the L1
# model keeps only a handful of inputs and drops country, supplier group and – surprisingly –
# almost all of the supplier's own problem history (it adds nothing beyond `risk_score` here).
# How *much* is at stake comes from the PO value, which is why it is the biggest € driver while
# it barely changes the probability. The template text adds a little through one component made of
# generic words (see its correlation with the number of items above). The buyers' free-text risk
# notes would predict almost perfectly but are treated as leakage (E12); clarifying when they are
# written is the most valuable open question for the customer.
#
# **Use.** A weekly ranked check list with reasons, sized to the team's capacity (4.6), plus a
# feedback loop: buyers record what they did and what happened, which gives the labels to measure
# the real avoided share (A9) and to retrain.
#
# **Forward Deployed AI Engineer view.** The value came less from the algorithm than from framing:
# defining a label the business cares about, keeping the evaluation honest (time split, no
# leakage), translating scores into € under explicit assumptions, and sizing the process to
# the team. The next steps are with the customer: confirm the assumptions (A1–A14), clarify the
# notes, and pilot the list with one buyer team.

# %%
summary = {
    "test_period": "Dec 2024 – Mar 2025", "test_months": round(months, 1), "test_pos": len(test_df),
    "test_risky": int(y_te.sum()), "alarms": int(flag_el.sum()), "alarm_rate": float(flag_el.mean()),
    "precision": float(y_te[flag_el].mean()), "recall": float(class_rates.hit_rate["risky"]),
    "cost_recall": float(cost_recall), "net_value_eur": float(net_value(y_te, c_te, flag_el)),
    "net_value_ci95_eur": [float(ci.loc["net_value_eur", "low_2.5%"]), float(ci.loc["net_value_eur", "high_97.5%"])],
    "pr_auc_model": float(ap0), "pr_auc_risk_score": float(average_precision_score(y_te, p_base)),
    "pr_auc_gain_ci95": [float(ci.loc["pr_auc_gain", "low_2.5%"]), float(ci.loc["pr_auc_gain", "high_97.5%"])],
    "recall_by_severity": by_sev.recall.round(3).to_dict(),
    "top_driver_groups": importance.index[:3].tolist(),
}
(RES_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
