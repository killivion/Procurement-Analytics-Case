# %% [markdown]
# ### 2.0 Framing decisions (made before the detailed analysis)
#
# These choices follow from the business question, not from the data, so they are fixed first.
#
# - **When is a PO scored? At creation (`bedat`, E2).** This is the earliest moment at which header,
#   items and supplier are known, and problem events follow 3–75 days later (1.5) – enough time
#   to act: confirm the date, expedite, prepare a backup supplier or an incoming inspection.
#   The same score could be shown even earlier, *while the buyer drafts the PO*: all inputs are
#   known then, and the buyer could still switch supplier or allow more lead time. Re-scoring the
#   PO during its life as reminders and confirmations arrive is a natural extension (section 6).
# - **Unit = one PO (`ebeln`).** Buyers act per order; item data are aggregated to the PO.
# - **What may be a feature?** Only what is known at creation: EKKO, EKPO, LFA1 and the history of
#   *earlier* POs. The PO's own events (and their comments) are its outcome – they define the
#   label and are never features (leakage, E3).
# - **Time-based split (E4).** Training Jan–Nov 2024, test Dec 2024 – Mar 2025, used once at the end.
#   Every analysis that informs a choice (label threshold, features, model, alarm threshold) uses
#   the training period only. A random split would let the model learn from the future.
# - **Success is measured in €, under the team's capacity (E7).** An alarm costs buyer time, a caught
#   problem saves part of its cost; the alarm threshold is set for net value (4.6), with explicit,
#   labelled assumptions.

# %% [markdown]
# ### 2.1 Risk label: definition and threshold (decision E1)
#
# **Definition.** A PO is *risky* (`po_risk_label = 1`) if at least one **problem event**
# (`LATE_DELIVERY`, `QUALITY_ISSUE`, `VENDOR_NOT_RESPONDING`) with **severity ≥ 3** occurs for it.
# Otherwise it is 0 – including POs without any event (confirmed in the initial call: no event
# means the PO ran normally).
#
# **Why severity ≥ 3?**
# - Severity is assigned by a human reviewer and is > 1 only for problem events, so it is the
#   most reliable signal of how bad an issue was. `event_type` itself is reliable (initial call).
# - Severity 1–2 problems are minor (e.g. a short delay absorbed by buffer); they would not
#   justify an escalation, an alternative supplier or extra safety stock. Flagging them would
#   spend the procurement team's attention on noise.
# - Severity ≥ 3 still leaves ≈ 16 % positives (493 training POs) – enough to train and evaluate a model.
# - The supplier signal (risk_score 4–5 vs 1–2) is clearly stronger at ≥ 3 than at ≥ 1, i.e. the
#   label captures something systematic rather than random small incidents (figure below).
# - ≥ 3 is the natural break in the data: POs that carry a risk note in their text (a buyer's warning sentence, see 3.1)
#   have a worst severity of exactly 3–5, all other POs almost only 0–2.
#
# The threshold is chosen on the **training period only**; the figure after the next cell shows
# the alternatives s = 1…5.
#
# ### 2.2 PO-level dataset: item aggregates joined with header and supplier
#
# One row per PO (`ebeln`): the EKKO header, joined with the supplier (LFA1) and these item
# aggregates from EKPO: number of items, total quantity, total value (Σ quantity × price,
# decision E9, assumption A11), mean and shortest requested lead time (`eindt − bedat`; the shortest lead time
# is the earliest delivery date relative to creation). The label is added from PO_EVENTS. Event
# columns are prefixed `out_` and never used as features.
#
# **Scope (decision E11): only POs with at least one item.** 732 POs (15 %) have a header but no
# items – no material, no quantity, no delivery date – and none of them has a single event. They
# are empty/never executed documents, not orders that ran smoothly. Keeping them would let the
# model learn the trivial rule "no items → safe" and inflate every metric. In production they
# would simply not be scored.

# %%
df_po = ekko.merge(lfa1, on="lifnr", how="left")
item_agg = ekpo.groupby("ebeln").agg(
    n_items=("ebelp", "size"), po_value=("item_value", "sum"), total_qty=("menge", "sum"),
    lead_time_mean=("lead_time_days", "mean"), lead_time_min=("lead_time_days", "min"),
)
df_po = df_po.merge(item_agg, on="ebeln", how="left")
df_po["out_n_events"] = df_po.ebeln.map(events.groupby("ebeln").size()).fillna(0).astype(int)
scope = df_po.groupby(df_po.n_items.notna().map({True: "with items", False: "without items"})).agg(
    POs=("ebeln", "size"), share_with_any_event=("out_n_events", lambda s: (s > 0).mean()))
display(scope.round(3))
n_empty = int(df_po.n_items.isna().sum())
df_po = df_po[df_po.n_items.notna()].reset_index(drop=True)
df_po["n_items"] = df_po["n_items"].astype(int)
print(f"Excluded {n_empty} POs without items; modelling population: {len(df_po):,} POs.", end=" ")

# outcome columns (known only after the PO) – prefixed out_ and never used as features
problem = events[events.is_problem]
df_po["out_max_problem_severity"] = df_po.ebeln.map(problem.groupby("ebeln").severity.max()).fillna(0).astype(int)
df_po["is_train"] = df_po.bedat < TRAIN_END

train = df_po[df_po.is_train]
thresholds = pd.DataFrame([{
    "threshold": s,
    "risky_share": (train.out_max_problem_severity >= s).mean(),
    "risky_pos": int((train.out_max_problem_severity >= s).sum()),
    "rate_risk_score_1_2": (train.loc[train.risk_score <= 2, "out_max_problem_severity"] >= s).mean(),
    "rate_risk_score_4_5": (train.loc[train.risk_score >= 4, "out_max_problem_severity"] >= s).mean(),
} for s in range(1, 6)])
thresholds["supplier_lift"] = thresholds.rate_risk_score_4_5 / thresholds.rate_risk_score_1_2

RISK_THRESHOLD = 3
df_po["po_risk_label"] = (df_po.out_max_problem_severity >= RISK_THRESHOLD).astype(int)
train = df_po[df_po.is_train]
print(f"Label: severity >= {RISK_THRESHOLD} -> risky share {df_po.po_risk_label.mean():.1%} overall, "
      f"{train.po_risk_label.mean():.1%} in training period ({train.po_risk_label.sum()} of {len(train)} POs)")
EDA.update(n_pos_without_items=n_empty, n_pos_in_scope=len(df_po), risk_threshold=RISK_THRESHOLD, risky_share_all=round(df_po.po_risk_label.mean(), 4),
           risky_share_train=round(train.po_risk_label.mean(), 4), risky_pos_all=int(df_po.po_risk_label.sum()),
           n_train=int(df_po.is_train.sum()), n_test=int((~df_po.is_train).sum()),
           threshold_table=thresholds.round(4).to_dict(orient="records"))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1.1]})
dist = train.out_max_problem_severity.value_counts().sort_index()
cols = [C_DARK if s >= RISK_THRESHOLD else C_SAGE for s in dist.index]
axes[0].bar(dist.index, dist.values, color=cols, width=0.7)
for s, v in dist.items():
    axes[0].text(s, v + 25, f"{v:,}", ha="center", fontsize=9)
axes[0].set_xticks(dist.index, ["no problem\nevent"] + [str(s) for s in dist.index[1:]])
axes[0].set_title("Worst problem severity per PO"); axes[0].set_xlabel("max severity"); axes[0].set_ylabel("POs (training period)")
axes[0].text(0.98, 0.9, f"risky (≥ {RISK_THRESHOLD})", color=C_DARK, ha="right", transform=axes[0].transAxes, fontweight="bold")
axes[0].text(0.98, 0.82, "not risky", color=C_SAGE, ha="right", transform=axes[0].transAxes, fontweight="bold")
axes[0].set_ylim(0, dist.max() * 1.1)

cols = [C_DARK if s == RISK_THRESHOLD else C_SAGE for s in thresholds.threshold]
axes[1].bar(thresholds.threshold, thresholds.risky_share, color=cols, width=0.65)
for _, r in thresholds.iterrows():
    axes[1].text(r.threshold, r.risky_share + 0.007, f"{r.risky_share:.1%}\n({r.risky_pos})", ha="center", fontsize=9)
axes[1].set_title("Risky share by threshold"); axes[1].set_xlabel("label = problem event with severity ≥ s")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[1].set_ylim(0, thresholds.risky_share.max() * 1.3)

axes[2].plot(thresholds.threshold, thresholds.rate_risk_score_4_5, "-o", color=C_DARK, lw=2, ms=8, label="suppliers with risk_score 4–5")
axes[2].plot(thresholds.threshold, thresholds.rate_risk_score_1_2, "-o", color=C_SAGE, lw=2, ms=8, label="suppliers with risk_score 1–2")
for _, r in thresholds.iterrows():
    axes[2].text(r.threshold, r.rate_risk_score_4_5 + 0.015, f"×{r.supplier_lift:.1f}", ha="center", fontsize=9, color=C_DARK)
axes[2].axvline(RISK_THRESHOLD, color=C_YELLOW, lw=2, zorder=0)
axes[2].set_title("Supplier signal by threshold"); axes[2].set_xlabel("threshold s"); axes[2].set_ylabel("risky share")
axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); axes[2].legend(fontsize=9)
fig.suptitle(f"Label: severity ≥ {RISK_THRESHOLD} keeps {train.po_risk_label.mean():.0%} of POs as risky and sharpens the supplier signal (risky suppliers ×{thresholds.set_index('threshold').supplier_lift[RISK_THRESHOLD]:.1f})",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig06_label_threshold")

# %% [markdown]
# ### 2.3 Which features could be useful? (training period only)
#
# A first look at what goes together with risky POs, before any model: the risky share per
# group with 95 % intervals (dashed line = overall share; a group whose interval crosses the line
# is not distinguishable from average). Three views: categorical attributes, the supplier, and
# size / lead time. The text is analysed in section 3; the full candidate list is screened in 4.2.

# %%
def rate_table(df, col):
    g = df.groupby(col).po_risk_label.agg(["sum", "size"])
    g["rate"] = g["sum"] / g["size"]
    g["lo"], g["hi"] = wilson(g["sum"], g["size"])
    return g

def dot_panel(ax, g, title, overall):
    y = np.arange(len(g))
    ax.hlines(y, g.lo, g.hi, color=C_SAGE, lw=3)
    ax.plot(g.rate, y, "o", color=C_DARK, ms=8)
    ax.axvline(overall, color=C_GREY, ls="--", lw=1)
    ax.set_yticks(y, [f"{i}  (n={n})" for i, n in zip(g.index, g["size"])], fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title, fontsize=11)

overall = train.po_risk_label.mean()
panels = [("risk_score", "Supplier risk_score (LFA1)"), ("country", "Supplier country"),
          ("bsart", "Document type"), ("bukrs", "Company code"), ("release_indicator", "Released?")]
fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
for ax, (col, title) in zip(axes, panels):
    dot_panel(ax, rate_table(train, col), title, overall)
fig.suptitle("Only the supplier risk_score separates risky POs; country, document type, company code and release status do not",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig08_risk_by_category")

# %% [markdown]
# **The supplier.** If suppliers have a persistent risk level, the share of risky POs a supplier
# had *in the past* is a leakage-free feature at PO creation (decision E2/E3). Check: supplier
# risky share in Jan–Jun vs. Jul–Nov 2024. With only ≈ 8 POs per supplier and half-year the shares are
# noisy, so the history feature is smoothed towards the overall rate (4.2).

# %%
h1 = train[train.bedat < "2024-07-01"].groupby("lifnr").po_risk_label.mean()
h2 = train[train.bedat >= "2024-07-01"].groupby("lifnr").po_risk_label.mean()
pers = pd.concat([h1.rename("h1"), h2.rename("h2")], axis=1).dropna().join(lfa1.set_index("lifnr").risk_score)
r_pers = pers[["h1", "h2"]].corr().iloc[0, 1]

sup = train.groupby("lifnr").agg(risky=("po_risk_label", "sum"), pos=("po_risk_label", "size"))
sup = sup.sort_values("risky", ascending=False)
cum_risky = sup.risky.cumsum() / sup.risky.sum()
share_sup = np.arange(1, len(sup) + 1) / len(sup)
top20 = cum_risky.iloc[int(0.2 * len(sup)) - 1]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
rs = sup.join(lfa1.set_index("lifnr").risk_score)
rng = np.random.default_rng(0)
axes[0].scatter(rs.risk_score + rng.uniform(-0.2, 0.2, len(rs)), rs.risky / rs.pos, s=22, color=C_DARK, alpha=0.6, edgecolor="white", linewidth=0.5)
axes[0].set_title("Supplier risky share vs risk_score"); axes[0].set_xlabel("risk_score (LFA1)"); axes[0].set_ylabel("risky share of supplier's POs")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

colors = pers.risk_score.map(lambda r: C_DARK if r >= 4 else (C_SAGE if r <= 2 else C_YELLOW))
axes[1].scatter(pers.h1 + rng.uniform(-0.01, 0.01, len(pers)), pers.h2 + rng.uniform(-0.01, 0.01, len(pers)), s=24, c=colors, edgecolor="white", linewidth=0.5)
lim = max(pers.h1.max(), pers.h2.max()) * 1.05
axes[1].plot([0, lim], [0, lim], color=C_GREY, ls="--", lw=1)
axes[1].set_xlim(0, lim); axes[1].set_ylim(0, lim)
axes[1].set_title("Same supplier, two half-years")
axes[1].set_xlabel("risky share Jan–Jun 2024"); axes[1].set_ylabel("risky share Jul–Nov 2024")
for lab, c in [("risk_score 4–5", C_DARK), ("risk_score 3", C_YELLOW), ("risk_score 1–2", C_SAGE)]:
    axes[1].scatter([], [], color=c, label=lab, s=30)
axes[1].legend(fontsize=9, loc="upper left")
for a in axes[1].xaxis, axes[1].yaxis:
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

axes[2].plot(np.r_[0, share_sup], np.r_[0, cum_risky.values], color=C_DARK, lw=2.5)
axes[2].plot([0, 1], [0, 1], color=C_GREY, ls="--", lw=1)
axes[2].plot([0.2, 0.2], [0, top20], color=C_YELLOW, lw=2); axes[2].plot([0, 0.2], [top20, top20], color=C_YELLOW, lw=2)
axes[2].text(0.22, top20 - 0.07, f"top 20 % of suppliers\n→ {top20:.0%} of risky POs", fontsize=10)
axes[2].set_title("Concentration of risky POs"); axes[2].set_xlabel("share of suppliers (most risky first)"); axes[2].set_ylabel("share of risky POs")
for a in axes[2].xaxis, axes[2].yaxis:
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.suptitle(f"Suppliers differ in risk (risk_score, concentration), but a supplier's past share predicts its future only weakly (r = {r_pers:.2f})",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig09_supplier_risk")
EDA.update(supplier_persistence_r=round(r_pers, 3), top20_suppliers_share_of_risky=round(float(top20), 3))

# %% [markdown]
# **Size and lead time.** Risky share per quintile of PO value, quantity and lead time, and per
# number of items.

# %%
fig, axes = plt.subplots(1, 4, figsize=(17, 4))
for ax, col, title in [(axes[0], "po_value", "PO value (€, quintiles)"), (axes[1], "total_qty", "Total quantity (quintiles)"),
                       (axes[2], "lead_time_mean", "Mean lead time (days, quintiles)")]:
    q = pd.qcut(train[col], 5)
    g = train.groupby(q, observed=True).po_risk_label.agg(["sum", "size"])
    lo, hi = wilson(g["sum"], g["size"])
    x = np.arange(len(g))
    ax.bar(x, g["sum"] / g["size"], color=C_DARK, width=0.65, yerr=[g["sum"] / g["size"] - lo, hi - g["sum"] / g["size"]], ecolor=C_SAGE, capsize=4)
    ax.set_xticks(x, [f"{iv.left:,.0f}–{iv.right:,.0f}" for iv in g.index], rotation=30, fontsize=8)
    ax.axhline(overall, color=C_GREY, ls="--", lw=1); ax.set_title(title, fontsize=11)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
g = train.groupby("n_items").po_risk_label.agg(["sum", "size"])
lo, hi = wilson(g["sum"], g["size"])
axes[3].bar(g.index, g["sum"] / g["size"], color=C_DARK, width=0.65, yerr=[g["sum"] / g["size"] - lo, hi - g["sum"] / g["size"]], ecolor=C_SAGE, capsize=4)
axes[3].axhline(overall, color=C_GREY, ls="--", lw=1); axes[3].set_title("Number of items", fontsize=11)
axes[3].set_xticks(g.index, [f"{i}\n(n={n})" for i, n in zip(g.index, g["size"])], fontsize=8)
axes[3].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[0].set_ylabel("risky share")
fig.suptitle("Bigger POs are riskier: the share rises with the number of items; value and quantity follow it, lead time hardly",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig10_numeric_drivers")

# %% [markdown]
# **What this suggests for the features.**
# - The supplier carries the signal: its `risk_score` clearly, its own past problems weakly but
#   persistently → time-correct, smoothed supplier history features (4.2).
# - Country, document type, company code and release status barely matter on their own.
# - **Size matters:** the risky share rises with the number of items (about 9 % with one item,
#   23 % with six). Value and quantity grow with the item count and show the same trend; lead
#   time hardly matters. The value also decides *how much* is at stake – it returns in the € business
#   case (4.6).
# - The text templates (section 3) add the order and material type.
