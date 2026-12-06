# %% [markdown]
# ### 2.1 Risk label: definition and threshold choice (decision E1)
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
# - Severity ≥ 3 still leaves ~15 % positives (~650 POs) – enough to train and evaluate a model.
# - The supplier signal (risk_score 4–5 vs 1–2) is clearly stronger at ≥ 3 than at ≥ 1, i.e. the
#   label captures something systematic rather than random small incidents (figure below).
# - ≥ 3 is the natural break in the data: POs that carry a risk note in their text (section 2.4)
#   have a worst severity of exactly 3–5, all other POs almost only 0–2.
#
# The threshold is chosen on the **training period only**; the sensitivity to s = 1…5 is reported.
#
# **Scope (decision E11): only POs with at least one item.** 732 POs (15 %) have a header but no
# items – no material, no quantity, no delivery date – and none of them has a single event. They
# are empty/never executed documents, not orders that ran smoothly. Keeping them would let the
# model learn the trivial rule "no items → safe" and inflate every metric. In production they
# would simply not be scored.

# %%
po = ekko.merge(lfa1, on="lifnr", how="left")
item_agg = ekpo.groupby("ebeln").agg(
    n_items=("ebelp", "size"), po_value=("item_value", "sum"), total_qty=("menge", "sum"),
    lead_time_mean=("lead_time_days", "mean"), lead_time_min=("lead_time_days", "min"),
)
po = po.merge(item_agg, on="ebeln", how="left")
po["out_n_events"] = po.ebeln.map(events.groupby("ebeln").size()).fillna(0).astype(int)
scope = po.groupby(po.n_items.notna().map({True: "with items", False: "without items"})).agg(
    POs=("ebeln", "size"), share_with_any_event=("out_n_events", lambda s: (s > 0).mean()))
display(scope.round(3))
n_empty = int(po.n_items.isna().sum())
po = po[po.n_items.notna()].reset_index(drop=True)
po["n_items"] = po["n_items"].astype(int)
print(f"Excluded {n_empty} POs without items; modelling population: {len(po):,} POs")

# outcome columns (known only after the PO) – prefixed out_ and never used as features
problem = events[events.is_problem]
po["out_max_problem_severity"] = po.ebeln.map(problem.groupby("ebeln").severity.max()).fillna(0).astype(int)
po["is_train"] = po.bedat < TRAIN_END

train = po[po.is_train]
thresholds = pd.DataFrame([{
    "threshold": s,
    "risky_share": (train.out_max_problem_severity >= s).mean(),
    "risky_pos": int((train.out_max_problem_severity >= s).sum()),
    "rate_risk_score_1_2": (train.loc[train.risk_score <= 2, "out_max_problem_severity"] >= s).mean(),
    "rate_risk_score_4_5": (train.loc[train.risk_score >= 4, "out_max_problem_severity"] >= s).mean(),
} for s in range(1, 6)])
thresholds["supplier_lift"] = thresholds.rate_risk_score_4_5 / thresholds.rate_risk_score_1_2
display(thresholds.round(3))

RISK_THRESHOLD = 3
po["po_risk_label"] = (po.out_max_problem_severity >= RISK_THRESHOLD).astype(int)
train = po[po.is_train]
print(f"Label: severity >= {RISK_THRESHOLD} -> risky share {po.po_risk_label.mean():.1%} overall, "
      f"{train.po_risk_label.mean():.1%} in training period ({train.po_risk_label.sum()} of {len(train)} POs)")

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
# **Censoring check.** Events arrive up to 90 days after the PO and the data end on 2025-06-19,
# so the newest POs could be under-labelled. The risky share per month stays flat, also for
# Jan–Mar 2025, so no correction is needed (descriptive check, not used for any model choice).

# %%
monthly_rate = po.groupby(po.bedat.dt.to_period("M")).po_risk_label.agg(["sum", "size"])
lo, hi = wilson(monthly_rate["sum"], monthly_rate["size"])
x = np.arange(len(monthly_rate))
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.fill_between(x, lo, hi, color=C_SAGE, alpha=0.35, linewidth=0, label="95 % interval")
ax.plot(x, monthly_rate["sum"] / monthly_rate["size"], "-o", color=C_DARK, lw=2, ms=7, label="risky share")
ax.axhline(po.po_risk_label.mean(), color=C_GREY, ls="--", lw=1)
ax.axvspan(x[monthly_rate.index >= TRAIN_END.to_period("M")][0] - 0.5, x[-1] + 0.5, color=C_TEAL, alpha=0.08)
ax.text(x[-1], hi.max(), "test period", ha="right", color=C_TEAL, fontsize=9)
ax.set_xticks(x, monthly_rate.index.astype(str), rotation=60)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_ylim(0, hi.max() * 1.15)
ax.set_title("Risky share per month is stable (≈ 9–16 %) – no sign that recent POs are under-labelled")
ax.legend(fontsize=9, loc="lower left")
save(fig, "fig07_label_over_time")

EDA.update(n_pos_without_items=n_empty, n_pos_in_scope=len(po), risk_threshold=RISK_THRESHOLD, risky_share_all=round(po.po_risk_label.mean(), 4),
           risky_share_train=round(train.po_risk_label.mean(), 4), risky_pos_all=int(po.po_risk_label.sum()),
           n_train=int(po.is_train.sum()), n_test=int((~po.is_train).sum()),
           threshold_table=thresholds.round(4).to_dict(orient="records"))

# %% [markdown]
# ### 2.2 What drives risk? (training period only)
#
# Risky share per group with 95 % intervals. The dashed line is the overall share. Groups whose
# interval crosses the line are not distinguishable from average.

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
# **Supplier history.** If suppliers have a persistent risk level, the share of risky POs a
# supplier had *in the past* is a leakage-free feature at PO creation (decision E2/E3).
# Check: supplier risky share in Jan–Jun 2024 vs. Jul–Nov 2024. With only ~12 POs per supplier
# and half-year the shares are noisy, so a weak correlation is expected; the history feature
# will be smoothed towards the overall rate.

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
print(f"Correlation supplier risky share H1 vs H2 2024: {r_pers:.2f}; supplier share vs risk_score: {rs.risky.div(rs.pos).corr(rs.risk_score):.2f}")
EDA.update(supplier_persistence_r=round(r_pers, 3), top20_suppliers_share_of_risky=round(float(top20), 3))

# %% [markdown]
# ### 2.3 Numerical drivers (training period)
#
# Risky share per quintile of PO value, quantity and lead time, and per number of items.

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
fig.suptitle("Size and lead time matter little: risky share stays near the average across all quintiles",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig10_numeric_drivers")

# %% [markdown]
# ### 2.4 Text signal (training period)
#
# Which words in `header_text` + `item_text` go together with risky POs? Words that occur in at
# least 40 training POs, ranked by the risky share of POs containing them. This is a first look;
# the model uses sentence embeddings instead of single words.

# %%
po_text = (ekko.set_index("ebeln").header_text + " " + ekpo.groupby("ebeln").item_text.agg(" ".join)).reindex(po.ebeln)
tokens = po_text.str.lower().str.findall(r"[a-zäöüß\-]{4,}").apply(set)
tok_train = tokens.reindex(train.ebeln)
y_train = train.set_index("ebeln").po_risk_label
exploded = tok_train.explode().rename("word").to_frame().join(y_train)
wstats = exploded.groupby("word").po_risk_label.agg(["sum", "size"]).query("size >= 40")
wstats["rate"] = wstats["sum"] / wstats["size"]
wstats["lo"], wstats["hi"] = wilson(wstats["sum"], wstats["size"])
top_w = pd.concat([wstats.nlargest(12, "rate"), wstats.nsmallest(8, "rate")]).sort_values("rate")

fig, ax = plt.subplots(figsize=(11, 6.5))
y = np.arange(len(top_w))
cols = [C_DARK if r > overall else C_SAGE for r in top_w.rate]
ax.hlines(y, top_w.lo, top_w.hi, color="#DDDDDD", lw=4)
ax.scatter(top_w.rate, y, color=cols, s=60, zorder=3)
ax.axvline(overall, color=C_GREY, ls="--", lw=1)
ax.set_yticks(y, [f"{w}  (n={n})" for w, n in zip(top_w.index, top_w["size"])], fontsize=9)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("risky share of POs whose texts contain the word (95 % interval)")
ax.set_title("Words in PO texts with the highest and lowest risky share")
save(fig, "fig11_text_words")
n_sig = int(((wstats.lo > overall) | (wstats.hi < overall)).sum())
print(f"{len(wstats)} frequent words; {n_sig} differ significantly from the average risky share ({overall:.1%})")
EDA.update(n_frequent_words=len(wstats), n_words_significant=n_sig)

# %% [markdown]
# ### 2.5 Risk notes in the PO texts – the strongest signal
#
# The texts consist of a template sentence plus an optional second sentence (a *note*). Some
# notes are explicit risk warnings written by the buyer, in German or English, e.g.
# "Vorlieferung war verspätet, erhöhte Aufmerksamkeit erforderlich." or
# "supplier operating at capacity limit, risk of delay."
#
# Below, every distinct note is listed with the risky share of the POs that carry it (training
# period). **Assumption (E12):** header and item texts are written when the PO is created and not
# edited after problems occur. In SAP texts can be changed later – this must be confirmed with the
# customer before go-live, otherwise the text signal would be leakage.

# %%
def note_of(text):
    parts = text.split(". ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[1].strip() else None

item_notes = ekpo.assign(note=ekpo.item_text.map(note_of)).dropna(subset=["note"])[["ebeln", "note"]]
head_notes = ekko.assign(note=ekko.header_text.map(note_of)).dropna(subset=["note"])[["ebeln", "note"]]
notes = pd.concat([head_notes.assign(field="header"), item_notes.assign(field="item")]).drop_duplicates(["ebeln", "note"])
notes = notes.merge(po[["ebeln", "po_risk_label", "is_train"]], on="ebeln")
nstats = notes[notes.is_train].groupby(["note", "field"]).po_risk_label.agg(["sum", "size"]).reset_index()
nstats["rate"] = nstats["sum"] / nstats["size"]
nstats = nstats.sort_values(["rate", "size"])
display(nstats.sort_values("rate", ascending=False).round(3))

RISK_NOTES = set(nstats.loc[(nstats.rate >= 0.95) & (nstats["size"] >= 10), "note"])  # derived on training data only
po["has_risk_note"] = po.ebeln.isin(notes.loc[notes.note.isin(RISK_NOTES), "ebeln"])
train = po[po.is_train]
cov = pd.crosstab(train.has_risk_note, train.po_risk_label)
print(f"{len(RISK_NOTES)} risk-note phrases (DE+EN). Training period:")
print(f"  POs with a risk note:    {cov.loc[True].sum():>5}  -> risky share {cov.loc[True, 1] / cov.loc[True].sum():.1%}")
print(f"  POs without a risk note: {cov.loc[False].sum():>5}  -> risky share {cov.loc[False, 1] / cov.loc[False].sum():.1%}")
print(f"  Risky POs that carry a note: {cov.loc[True, 1] / cov[1].sum():.1%}")

fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={"width_ratios": [1.9, 0.8, 1.1]})
y = np.arange(len(nstats))
cols = [C_DARK if n in RISK_NOTES else C_SAGE for n in nstats.note]
axes[0].barh(y, nstats.rate, color=cols, height=0.7)
labels = [(n if len(n) <= 62 else n[:60] + "…") + f"  (n={k})" for n, k in zip(nstats.note, nstats["size"])]
axes[0].set_yticks(y, labels, fontsize=8)
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[0].axvline(train.po_risk_label.mean(), color=C_GREY, ls="--", lw=1)
axes[0].set_title("Risky share per text note", fontsize=11); axes[0].set_xlim(0, 1.05)

share = train.groupby("has_risk_note").po_risk_label.mean()
counts = train.has_risk_note.value_counts()
axes[1].bar([0, 1], [share[False], share[True]], color=[C_SAGE, C_DARK], width=0.6)
for i, key in enumerate([False, True]):
    axes[1].text(i, share[key] + 0.02, f"{share[key]:.1%}\n({counts[key]:,} POs)", ha="center", fontsize=10)
axes[1].set_xticks([0, 1], ["no risk note", "risk note"]); axes[1].set_ylim(0, 1.15)
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[1].set_title("Risky share", fontsize=11)

sev = pd.crosstab(train.out_max_problem_severity, train.has_risk_note)
x = np.arange(len(sev))
axes[2].bar(x - 0.2, sev[False], width=0.4, color=C_SAGE, label="no risk note")
axes[2].bar(x + 0.2, sev[True], width=0.4, color=C_DARK, label="risk note")
axes[2].set_xticks(x, ["none"] + [str(i) for i in sev.index[1:]]); axes[2].set_yscale("log")
axes[2].axvline(RISK_THRESHOLD - 0.5, color=C_YELLOW, lw=2)
axes[2].set_title("Worst problem severity (log scale)", fontsize=11); axes[2].set_xlabel("max severity"); axes[2].legend(fontsize=9)
fig.suptitle(f"Buyers already write the warning into the order: {cov.loc[True, 1] / cov[1].sum():.0%} of risky POs carry a risk note, and every PO with one turned risky",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig12_risk_notes")
EDA.update(n_risk_note_phrases=len(RISK_NOTES), risky_share_with_note_train=round(float(share[True]), 4),
           risky_share_without_note_train=round(float(share[False]), 4),
           share_risky_with_note_train=round(float(cov.loc[True, 1] / cov[1].sum()), 4),
           share_pos_with_note_train=round(float(train.has_risk_note.mean()), 4))

# %%
import json
with open(RES_DIR / "eda_summary.json", "w") as f:
    json.dump(EDA, f, indent=2, default=float)
print(json.dumps({k: v for k, v in EDA.items() if k != "threshold_table"}, indent=2, default=float))
