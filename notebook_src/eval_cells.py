# %% [markdown]
# ### 5.1 Model evaluation
#
# Everything in this section is measured on the **test period (Dec 2024 – Mar 2025)**, which was
# not used for any choice. The alarm list is ranked by expected loss (4.6); the threshold and the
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

# per class: share of risky and non-risky POs that get an alarm
class_rates = pd.DataFrame({
    "POs": [int((y_te == 1).sum()), int((y_te == 0).sum())],
    "flagged": [int((flag_el & (y_te == 1)).sum()), int((flag_el & (y_te == 0)).sum())],
}, index=["risky", "not risky"]).assign(hit_rate=lambda d: d.flagged / d.POs)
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
#
# Suppliers, countries and PO types were already compared one by one in 2.3: only the supplier
# (`risk_score`, its history) stands out there; the model below shows which of them it keeps.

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

# what the kept text components measure: mostly the number of items (generic words repeat per item)
n_items_te = test_df.ebeln.map(feat.set_index("ebeln").n_items).values
X_names = list(prep.get_feature_names_out())
text_r = {n: np.corrcoef(prep.transform(test_df)[:, X_names.index(n)], n_items_te)[0, 1]
          for n in coefs.index if n.startswith("truncatedsvd")}
print(f"{(lr.coef_[0] != 0).sum()} of {lr.coef_.shape[1]} model columns are non-zero; correlation of the kept text "
      f"component(s) with the number of items: {', '.join(f'{r:+.2f}' for r in text_r.values())}")

# %% [markdown]
# ### 5.3 How a procurement team would use it
#
# **A weekly "POs to check" list**, not a black-box score. Every new PO is scored at creation; the list
# is sorted by expected loss (risk × € at stake) and cut at the review capacity. Each line shows
# *why* the PO is on the list (the features that push its score up the most), so the buyer knows
# what to check: a supplier with recent severe problems → call and confirm the date; a supplier
# with quality history → plan an incoming inspection.
#
# Example: the alarms of the first test week, highest expected loss first (outcome shown for
# illustration only – it is not known when the list is produced). Most alarms are false alarms
# (precision ≈ 28 %): the list says where a check is worth the time, not which PO will fail.
#
# Below the list, one worked example: the caught risky PO with the highest expected loss in the test
# period, with its reasons, its rank in that week's list and what later happened (`results/example_po.json`).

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
              [week.values & flag_el].sort_values("expected_loss_eur", ascending=False))
alarm_list["why"] = [reasons(i) for i in alarm_list.index]
print(f"first test week: {week.sum()} new POs, {flag_el[week.values].sum()} alarms")
display(alarm_list)

# one worked example for the deck: the caught risky PO with the highest expected loss in the test period
cand = np.where(flag_el & (y_te == 1))[0]
ex = int(cand[np.argmax(score_el[cand])])
row = test_df.iloc[ex]
raw = feat.set_index("ebeln").loc[row.ebeln]  # raw values known at creation
wk = (test_df.bedat.dt.to_period("W") == row.bedat.to_period("W")).values
ev = events[events.ebeln == row.ebeln].sort_values("event_ts")
prob = ev[ev.is_problem & (ev.severity >= RISK_THRESHOLD)]
top = contrib.iloc[ex].sort_values(ascending=False).head(3)
example_po = {
    "ebeln": str(row.ebeln), "created": str(row.bedat.date()), "supplier_group": str(raw.supplier_group),
    "country": str(raw.country), "po_value_eur": float(raw.po_value), "n_items": int(raw.n_items),
    "risk_score": float(raw.risk_score), "lead_time_mean_days": float(raw.lead_time_mean),
    "risk_prob": float(p_main[ex]), "base_rate_test": float(y_te.mean()), "expected_loss_eur": float(score_el[ex]),
    "rank_in_week": int((score_el[wk] > score_el[ex]).sum() + 1), "alarms_in_week": int(flag_el[wk].sum()),
    "pos_in_week": int(wk.sum()),
    "reasons": [REASON_LABELS.get(k, k) for k, v in top.items() if v > 0],
    "outcome_events": [{"type": str(e.event_type), "severity": int(e.severity), "days_after_po": int(e.days_after_po)}
                       for e in prob.itertuples()],
    "first_problem_days_after_po": int(prob.days_after_po.min()),
    "realised_cost_eur": float(row.cost), "avoidable_cost_eur": float(BA["avoidable"] * row.cost),
    "check_cost_eur": float(ALARM_COST),
}
_ = (RES_DIR / "example_po.json").write_text(json.dumps(example_po, indent=2))
display(pd.Series(example_po).to_frame("example PO"))

# %% [markdown]
# ### 5.4 Annual impact and where to look first
#
# Management thinks per year and per supplier. Two views, both resting on the cost assumptions
# A1–A14 (4.6):
#
# - **Per year.** What PO problems cost in the last full calendar year (2024, observed events
#   valued with A1–A14), and the model's net value from the four test months scaled to twelve.
#   The scaling assumes the test months are typical; seasonality is not checked.
# - **Hotspots.** Realised risk cost as a share of order value, per supplier, country and material
#   class, over the full history (Jan 2024 – Mar 2025). This is description, not a model choice. Material numbers
#   are almost all unique (one item each), so the material *class* (the prefix of `matnr`) is
#   the only material level with enough POs.

# %%
annual = 12 / months
year = data[data.bedat.dt.year == 2024]
val = test_value[test_value.avoidable == BA["avoidable"]].set_index("model").net_value_eur
gross_te = BA["avoidable"] * c_te[flag_el & (y_te == 1)].sum()  # avoided cost before review effort
gross_down_te = BA["avoidable"] * test_df.cost_downstream.values[flag_el & (y_te == 1)].sum()  # of which downstream (A14)
annual_impact = {
    "basis_year": 2024, "pos_per_year": len(year), "order_value_per_year_eur": float(year.po_value.sum()),
    "risk_cost_per_year_eur": float(year.cost.sum()), "risk_cost_share_of_order_value": float(year.cost.sum() / year.po_value.sum()),
    "annualisation_factor": annual,
    "net_value_per_year_eur": float(val[MAIN_EL] * annual),
    "net_value_per_year_ci95_eur": [float(ci.loc["net_value_eur", q] * annual) for q in ["low_2.5%", "high_97.5%"]],
    "net_value_per_year_risk_score_eur": float(val[BASE] * annual),
    "net_value_per_year_random_eur": float(val[f"benchmark: random {BA['capacity_share']:.0%} of POs"] * annual),
    "alarms_per_year": float(flag_el.sum() * annual), "alarms_per_week": float(flag_el.sum() / (months * 52 / 12)),
    "review_cost_per_year_eur": float(flag_el.sum() * ALARM_COST * annual),
    "avoided_cost_per_year_eur": float(gross_te * annual),
    "avoided_direct_cost_per_year_eur": float((gross_te - gross_down_te) * annual),  # handling + PO-value share
    "avoided_downstream_cost_per_year_eur": float(gross_down_te * annual),  # A14 downstream damage
    "downstream_cost_per_year_eur": float(year.cost_downstream.sum()),
    "return_per_euro_review": float(gross_te / (flag_el.sum() * ALARM_COST)),
    "risky_share_2024": float(year.po_risk_label.mean()),
    # avoidable share (A9) at which avoided cost equals review effort: below it the list does not pay
    "break_even_avoidable_share": float(flag_el.sum() * ALARM_COST / c_te[flag_el & (y_te == 1)].sum()),
    # a one-quarter pilot (13 weeks) at the test-period rates
    "pilot_weeks": 13,
    "pilot_checks": float(flag_el.sum() / (months * 52 / 12) * 13),
    "pilot_expected_real_problems": float(flag_el.sum() / (months * 52 / 12) * 13 * y_te[flag_el].mean()),
    "pilot_buyer_hours_per_week": float(flag_el.sum() / (months * 52 / 12) * (BA["review_hours"] + BA["action_hours"])),
    "precision_test": float(y_te[flag_el].mean()), "base_rate_test": float(y_te.mean()),
    # net value per year for each ranking and avoidable share (A9 sensitivity), same scaling
    "net_value_per_year_by_ranking": {m: {str(a): float(v * annual) for a, v in g.set_index("avoidable").net_value_eur.items()}
                                      for m, g in test_value.groupby("model")},
}
display(pd.Series(annual_impact).to_frame("value"))
print(f"break-even: the list pays as long as a check avoids ≥ {annual_impact['break_even_avoidable_share']:.0%} of a caught "
      f"problem's cost (A9 assumes {BA['avoidable']:.0%}); a 13-week pilot ≈ {annual_impact['pilot_checks']:.0f} checks, "
      f"≈ {annual_impact['pilot_expected_real_problems']:.0f} real problems, ≈ {annual_impact['pilot_buyer_hours_per_week']:.0f} buyer h/week")
_ = (RES_DIR / "annual_impact.json").write_text(json.dumps(annual_impact, indent=2, default=float))

# hotspots: realised risk cost / order value over the full history
hist = data[["ebeln", "po_value", "cost", "po_risk_label", "country"]].merge(
    ekko[["ebeln", "lifnr"]], on="ebeln").merge(lfa1[["lifnr", "name1"]], on="lifnr")
items = ekpo[ekpo.ebeln.isin(hist.ebeln)].assign(material_class=lambda d: d.matnr.str.split("-").str[0])
items["value_share"] = items.item_value / items.groupby("ebeln").item_value.transform("sum")
items = items.merge(hist[["ebeln", "cost", "po_risk_label"]], on="ebeln")
items["cost"] *= items.value_share  # PO cost split over its items by value
items["po_value"] = items.item_value

def hotspot(df, by):
    out = df.groupby(by).agg(order_value_eur=("po_value", "sum"), risk_cost_eur=("cost", "sum"))
    out["risk_cost_pct_of_value"] = out.risk_cost_eur / out.order_value_eur
    out["share_of_risk_cost"] = out.risk_cost_eur / out.risk_cost_eur.sum()
    return out.sort_values("risk_cost_pct_of_value", ascending=False).assign(dimension=by)

hist["supplier_group"] = hist.name1.str.split().str[0]  # 10 groups, each a German and an English entity
hot = {"supplier": hotspot(hist, "name1"), "supplier group": hotspot(hist, "supplier_group"), "country": hotspot(hist, "country"),
       "material class": hotspot(items, "material_class")}
overall = hist.cost.sum() / hist.po_value.sum()
pd.concat([h.rename_axis("group").reset_index() for h in hot.values()]).to_csv(RES_DIR / "hotspots.csv", index=False)
for name, h in hot.items():
    print(f"{name}: {len(h)} groups, risk cost {h.risk_cost_pct_of_value.min():.1%} – "
          f"{h.risk_cost_pct_of_value.max():.1%} of order value (overall {overall:.1%})")
display(hot["supplier"].head(5).round(3))

# figure: suppliers ranked by risk cost as % of order value
h = hot["supplier"].iloc[::-1]
top = h.index.isin(hot["supplier"].index[:5])
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(h.index, h.risk_cost_pct_of_value * 100, color=np.where(top, C_DARK, C_SAGE), height=0.7)
ax.axvline(overall * 100, color=C_INK2, lw=1, ls="--")
ax.text(overall * 100, len(h) - 0.2, f" all suppliers {overall:.1%}", color=C_INK2, fontsize=9, va="bottom")
for i, (v, s) in enumerate(zip(h.risk_cost_pct_of_value, h.share_of_risk_cost)):
    if top[i]:
        ax.text(v * 100 + 0.1, i, f"{v:.1%}", va="center", fontsize=9, color=C_INK)
ax.set_xlabel("risk cost as % of order value (Jan 2024 – Mar 2025, assumption-based)")
ax.set_title("Five suppliers lose clearly more of their order value to PO problems", loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "hotspots_suppliers")

# %% [markdown]
# **Reading.** PO problems cost about 6 % of the order value (assumption-based). The share varies
# most between suppliers (about 3 % to 10 %), less between countries (about 4 % to 8 %) and hardly
# between material classes (about 6 % to 7 %). Supplier is the lever for extra attention. Region
# and material add little, which matches what the model keeps (5.2). For the five suppliers at the
# top, a supplier conversation (root causes, dates, quality plan) adds value beyond the PO-level
# check list. Per-supplier rates rest on a few dozen risky POs each, so read them as a ranking,
# not as exact values. The 20 supplier names are 10 company groups (a German and an English entity
# each); entities of one group differ, and at group level Zeta is highest. The annual figures assume
# that 2024 and the test months are typical. The value per year is still an extrapolation of four
# months. Of the avoided cost per year, about three quarters is direct (handling time, loss on the
# PO value) and about a quarter downstream damage (A14) – see `avoided_direct_cost_per_year_eur` and
# `avoided_downstream_cost_per_year_eur` above.

# %% [markdown]
# ### 5.5 Conclusions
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
# it barely changes the probability. Lead time enters only weakly. The template text adds a little
# through one component made of generic words (see its correlation with the number of items
# above). The risk notes stay excluded (E12, see section 6).
#
# **Use.** A weekly ranked check list with reasons, sized to the team's capacity (4.8), plus a
# feedback loop: buyers record what they did and what happened, which gives the labels to measure
# the real avoided share (A9) and to retrain.
#
# **Forward Deployed AI Engineer view.** The value came less from the algorithm than from framing:
# defining a label the business cares about, keeping the evaluation honest (time split, no
# leakage), translating scores into € under explicit assumptions, and sizing the process to
# the team. The next steps are with the customer (section 6): confirm the assumptions (A1–A14; how the € result changes with them: 7.3),
# clarify the notes, and pilot the list with one buyer team.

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
_ = (RES_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
