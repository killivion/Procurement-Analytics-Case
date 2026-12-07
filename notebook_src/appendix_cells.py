# %% [markdown]
# ## 7 – Appendix: Additional Information
#
# **Not needed to follow the main line.** These checks back up choices made above; each says
# why it is here.

# ### 7.1 Is the label complete for the newest POs? (censoring check)
#
# *Why it is here:* it supports the label (2.1) and the test period. Events arrive up to 90 days
# after the PO and the data end on 2025-06-19, so the newest POs could be under-labelled. The
# risky share per month stays flat, also for Jan–Mar 2025, so no correction is needed
# (descriptive check, not used for any model choice).

# %%
monthly_rate = df_po.groupby(df_po.bedat.dt.to_period("M")).po_risk_label.agg(["sum", "size"])
lo, hi = wilson(monthly_rate["sum"], monthly_rate["size"])
x = np.arange(len(monthly_rate))
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.fill_between(x, lo, hi, color=C_SAGE, alpha=0.35, linewidth=0, label="95 % interval")
ax.plot(x, monthly_rate["sum"] / monthly_rate["size"], "-o", color=C_DARK, lw=2, ms=7, label="risky share")
ax.axhline(df_po.po_risk_label.mean(), color=C_GREY, ls="--", lw=1)
ax.axvspan(x[monthly_rate.index >= TRAIN_END.to_period("M")][0] - 0.5, x[-1] + 0.5, color=C_TEAL, alpha=0.08)
ax.text(x[-1], hi.max(), "test period", ha="right", color=C_TEAL, fontsize=9)
ax.set_xticks(x, monthly_rate.index.astype(str), rotation=60)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_ylim(0, hi.max() * 1.15)
ax.set_title("Risky share per month is stable (≈ 9–16 %) – no sign that recent POs are under-labelled")
ax.legend(fontsize=9, loc="lower left")
save(fig, "fig07_label_over_time")

# %% [markdown]
# ### 7.2 Full model comparison (all 30 configurations)
#
# *Why it is here:* 4.5 shows only the leading configurations. The full table shows that many
# variants lie within the fold-to-fold spread (`pr_auc_sd`) of the winner, i.e. the choice among
# them matters little.

# %%
display(cv_results.round(3))

# %% [markdown]
# ### 7.3 Sensitivity: does the business case hold under other assumptions?
#
# *Why it is here:* the € figures in 4.6–4.8 rest on assumptions (A1–A14). For each pair of *avoidable share* (A9) and *hours per alarm* (A2 + A12) the threshold is chosen
# again on the validation period (expected-loss ranking, capacity 20 %) and the test net value is
# reported. The framed cell is the base case.

# %%
AVOIDABLE_GRID = np.round(np.arange(0.1, 0.95, 0.1), 1)
HOURS_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]
sens_rows = []
for a in AVOIDABLE_GRID:
    for h in HOURS_GRID:
        kw = {"avoidable": a, "alarm_cost": h * BA["hourly_rate_eur"]}
        t, _, _ = best_threshold(y_val, c_val, SCORES_VAL[MAIN_EL], **kw)
        flag = SCORES_TE[MAIN_EL] >= t
        sens_rows.append({"avoidable": a, "alarm_hours": h, "alarm_cost_eur": kw["alarm_cost"], "alarm_rate": flag.mean(),
                          "net_value_eur": net_value(y_te, c_te, flag, **kw)})
sensitivity = pd.DataFrame(sens_rows)
sensitivity.to_csv(RES_DIR / "sensitivity_grid.csv", index=False)

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

grid = sensitivity.pivot(index="alarm_hours", columns="avoidable", values="net_value_eur") / 1000
lim = np.abs(grid.values).max()
cmap = LinearSegmentedColormap.from_list("div", ["#B5651D", "#F2F2F2", C_DARK])
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.imshow(grid.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i, h in enumerate(grid.index):
    for j, a in enumerate(grid.columns):
        v = grid.iloc[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9, color="white" if abs(v) > 0.55 * lim else C_INK)
bi, bj = HOURS_GRID.index(BA["review_hours"] + BA["action_hours"]), list(AVOIDABLE_GRID).index(BA["avoidable"])
ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=C_INK, lw=2))
ax.set_xticks(range(len(grid.columns)), [f"{a:.0%}" for a in grid.columns])
ax.set_yticks(range(len(grid.index)), [f"{h:g} h ({h * BA['hourly_rate_eur']:.0f} €)" for h in grid.index])
ax.set(xlabel="share of a risky PO's cost avoided by an early alarm (A9)", ylabel="work per alarm (A2 + A12)")
ax.grid(False)
ax.set_title("Test net value (k€, Dec 2024–Mar 2025) under other assumptions; framed = base case")
fig.tight_layout()
save(fig, "sensitivity_grid")

# %% [markdown]
# ### 7.4 Index of decisions (E1–E14)
#
# *Why it is here:* the text refers to decisions by number; this is where each is made.
#
# | # | Decision | Where |
# |---|---|---|
# | E1 | Risky = ≥ 1 problem event with severity ≥ 3 | 2.1 |
# | E2 | Score each PO at creation (`bedat`); features only from data known then | 2.0 |
# | E3 | The PO's own events and comments are outcome, never features | 2.0 |
# | E4 | Time-based split; all choices via expanding-window CV inside the training period | 2.0, 4.4 |
# | E5 | Text = template sentences only; sentence embeddings vs. TF-IDF | 3.2, 3.3 |
# | E6 | Baselines → L1 logistic regression → gradient boosting; main model L1 logit + TF-IDF | 4.5 |
# | E7 | Headline metric: € net value; threshold set on validation; alarms ranked by expected loss | 4.6 |
# | E8 | Supplier `risk_score` used as a feature; origin unknown (assumption), ablation without it | 4.5 |
# | E9 | PO value = Σ quantity × price (`price` assumed to be the unit price) | 1.4 |
# | E11 | Scope: only POs with ≥ 1 item (732 empty POs excluded) | 2.2 |
# | E12 | Buyers' risk notes are treated as leakage and not used | 3.1 |
# | E13 | Feature pre-selection on training data (signal test, one feature per correlated group) | 4.2 |
# | E14 | € cost of a risky PO weighted by severity; all assumptions A1–A14 in one cell | 4.6 |
#
# (E10 concerns the slide language and is not part of this notebook.)
