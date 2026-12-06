# %% [markdown]
# ### 1.1 Analysis setup
#
# Shared plotting style (colours from the cavalis slide master), output folders and the
# **time split** used everywhere: every analysis that informs a modelling choice uses only the
# training period (`bedat` before 2024-12-01); Dec 2024 – Mar 2025 is held out for the final test.

# %%
import re
from pathlib import Path

FIG_DIR, RES_DIR = Path("figures"), Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

# cavalis master colours (slide 6); checked for colour-blind separation
C_DARK, C_SAGE, C_YELLOW, C_TEAL = "#314A43", "#8DAB8E", "#F7C329", "#0097A7"
C_GREY, C_INK, C_INK2, C_BG = "#B0B0B0", "#242424", "#595959", "#F3F4EA"
SEV_COLORS = {1: "#C8C8C8", 2: "#A9BFA9", 3: "#6F8F72", 4: "#45625A", 5: "#1F302B"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": C_INK2, "xtick.color": C_INK2, "ytick.color": C_INK2, "text.color": C_INK,
    "axes.edgecolor": C_GREY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})

def save(fig, name):
    """Save a figure for the slides/logbook and show it inline."""
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.show()

def wilson(k, n, z=1.96):
    """95% Wilson interval for a share k/n (robust for small groups)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return mid - half, mid + half

TRAIN_END = pd.Timestamp("2024-12-01")
PROBLEM_EVENTS = ["LATE_DELIVERY", "QUALITY_ISSUE", "VENDOR_NOT_RESPONDING"]
EDA = {}  # key numbers, written to results/eda_summary.json

# %% [markdown]
# ### 1.2 Typed copies and data quality
#
# Keys are cast to string, dates parsed. Then: duplicates, missing values and referential
# integrity between the four tables.

# %%
lfa1 = df_lfa1.copy()
ekko = df_ekko.copy()
ekpo = df_ekpo.copy()
events = df_po_events.copy()

for df in (lfa1, ekko):
    df["lifnr"] = df["lifnr"].astype(str)
for df in (ekko, ekpo, events):
    df["ebeln"] = df["ebeln"].astype(str)
ekko["bedat"] = pd.to_datetime(ekko["bedat"])
ekpo["eindt"] = pd.to_datetime(ekpo["eindt"])
events["event_ts"] = pd.to_datetime(events["event_ts"])
ekko["release_indicator"] = ekko["release_indicator"].astype(str).str.lower().eq("true")

quality = pd.DataFrame({
    "rows": [len(lfa1), len(ekko), len(ekpo), len(events)],
    "duplicate keys": [lfa1.lifnr.duplicated().sum(), ekko.ebeln.duplicated().sum(),
                       ekpo.duplicated(["ebeln", "ebelp"]).sum(), events.id.duplicated().sum()],
    "missing values": [lfa1.isna().sum().sum(), ekko.isna().sum().sum(),
                       ekpo.isna().sum().sum(), events.isna().sum().sum()],
    "orphan foreign keys": [0, (~ekko.lifnr.isin(lfa1.lifnr)).sum(),
                            (~ekpo.ebeln.isin(ekko.ebeln)).sum(), (~events.ebeln.isin(ekko.ebeln)).sum()],
}, index=["LFA1", "EKKO", "EKPO", "PO_EVENTS"])
display(quality)

n_no_items = (~ekko.ebeln.isin(ekpo.ebeln)).sum()
print(f"POs without any item: {n_no_items} ({n_no_items / len(ekko):.1%}) -> see scope decision in 2.1")
print("Distinct supplier names:", lfa1.name1.nunique(), "for", lfa1.lifnr.nunique(), "supplier numbers -> lifnr is the key")
print("PO date range:", ekko.bedat.min().date(), "to", ekko.bedat.max().date())
print("Event date range:", events.event_ts.min().date(), "to", events.event_ts.max().date())

# %% [markdown]
# ### 1.3 Data model
#
# One PO header (EKKO) has 0–6 items (EKPO), belongs to one supplier (LFA1) and has 0–5
# communication events (PO_EVENTS). The label comes from the events, the features from the
# other three tables.

# %%
fig, ax = plt.subplots(figsize=(12.5, 4.6))
ax.set_axis_off(); ax.set_xlim(0, 12.6); ax.set_ylim(0, 4.6)
boxes = {
    "LFA1\nSupplier master": (0.1, 2.9, f"{len(lfa1):,} suppliers\nlifnr · name1 · country\nrisk_score", C_SAGE),
    "EKKO\nPO header": (4.5, 2.9, f"{len(ekko):,} purchase orders\nebeln · lifnr · bukrs · bedat · bsart\nrelease_indicator · header_text", C_DARK),
    "EKPO\nPO items": (4.5, 0.2, f"{len(ekpo):,} items (0–6 per PO)\nmatnr · menge · price · eindt\nitem_text", C_SAGE),
    "PO_EVENTS\nEvents": (8.9, 2.9, f"{len(events):,} events (0–5 per PO)\nevent_type · severity\nevent_ts · comment", C_YELLOW),
}
for title, (x, y, body, col) in boxes.items():
    ax.add_patch(plt.Rectangle((x, y), 3.6, 1.5, facecolor="white", edgecolor=col, linewidth=2.5))
    ax.add_patch(plt.Rectangle((x, y + 1.0), 3.6, 0.5, facecolor=col, edgecolor=col, linewidth=2.5))
    ax.text(x + 0.12, y + 1.25, title.replace("\n", " – "), va="center", fontweight="bold",
            color="white" if col == C_DARK else C_INK, fontsize=10.5)
    ax.text(x + 0.12, y + 0.5, body, va="center", fontsize=9, color=C_INK2)
arrow = dict(arrowstyle="-|>", color=C_INK2, lw=1.5)
ax.annotate("", xy=(3.75, 3.65), xytext=(4.5, 3.65), arrowprops=arrow); ax.text(4.12, 3.8, "lifnr", ha="center", fontsize=9)
ax.annotate("", xy=(6.3, 1.75), xytext=(6.3, 2.85), arrowprops=arrow); ax.text(6.4, 2.25, "ebeln", fontsize=9)
ax.annotate("", xy=(8.85, 3.65), xytext=(8.15, 3.65), arrowprops=arrow); ax.text(8.5, 3.8, "ebeln", ha="center", fontsize=9)
ax.text(8.9, 2.45, "Label source: problem events\n(only known after the PO is created)", fontsize=9, color=C_INK2, va="top")
ax.text(0.1, 2.45, "Features: available at PO creation", fontsize=9, color=C_INK2, va="top")
ax.set_title("Four SAP-style tables, joined on supplier (lifnr) and PO number (ebeln)")
save(fig, "fig01_data_model")

# %% [markdown]
# ### 1.4 PO volume, suppliers and regions

# %%
ekpo = ekpo.merge(ekko[["ebeln", "bedat"]], on="ebeln", how="left")
ekpo["item_value"] = ekpo["menge"] * ekpo["price"]  # assumption: price = unit price (E9)
ekpo["lead_time_days"] = (ekpo["eindt"] - ekpo["bedat"]).dt.days

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [2.2, 1.2, 1.2]})
monthly = ekko.groupby(ekko.bedat.dt.to_period("M")).size()
axes[0].bar(monthly.index.astype(str), monthly.values, color=[C_DARK if p < TRAIN_END.to_period("M") else C_TEAL for p in monthly.index], width=0.8)
axes[0].set_title("POs per month"); axes[0].tick_params(axis="x", rotation=60)
axes[0].text(0.01, 0.97, "■ training period   ", color=C_DARK, transform=axes[0].transAxes, va="top", fontsize=9)
axes[0].text(0.26, 0.97, "■ test period (held out)", color=C_TEAL, transform=axes[0].transAxes, va="top", fontsize=9)
axes[0].set_ylim(0, monthly.max() * 1.15)

per_sup = ekko.groupby("lifnr").size()
axes[1].hist(per_sup, bins=range(per_sup.min(), per_sup.max() + 2, 2), color=C_SAGE, edgecolor="white")
axes[1].set_title("POs per supplier"); axes[1].set_xlabel("POs"); axes[1].set_ylabel("suppliers")

country = ekko.merge(lfa1, on="lifnr").country.value_counts()
axes[2].barh(country.index[::-1], country.values[::-1], color=C_DARK, height=0.7)
for i, v in enumerate(country.values[::-1]):
    axes[2].text(v + 20, i, f"{v:,}", va="center", fontsize=9)
axes[2].set_title("POs by supplier country"); axes[2].set_xlim(0, country.max() * 1.18)
fig.suptitle("Even order flow: ~330 POs per month, ~25 per supplier, most orders go to German suppliers", x=0.01, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, "fig02_po_volume")

EDA.update(n_suppliers=len(lfa1), n_pos=len(ekko), n_items=len(ekpo), n_events=len(events),
           pos_per_month_mean=round(monthly.mean(), 1), pos_per_supplier_median=float(per_sup.median()))

# %% [markdown]
# ### 1.5 Numerical distributions (items and POs)

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, col, title, xlabel in [
    (axes[0], "menge", "Quantity per item", "units"),
    (axes[1], "price", "Price per item", "€ (unit price, assumption)"),
    (axes[2], "item_value", "Item value", "€ = quantity × price"),
    (axes[3], "lead_time_days", "Requested lead time", "days from PO creation to delivery date"),
]:
    x = ekpo[col]
    upper = x.quantile(0.99)
    ax.hist(x.clip(upper=upper), bins=40, color=C_DARK, edgecolor="white", linewidth=0.5)
    ax.axvline(x.median(), color=C_YELLOW, lw=2)
    ax.text(x.median(), ax.get_ylim()[1] * 0.92, f" median {x.median():,.0f}", fontsize=9)
    ax.set_title(title); ax.set_xlabel(xlabel)
axes[0].set_ylabel("items")
fig.suptitle("Item values are right-skewed (median ~600 €, long tail); lead times spread evenly up to 60 days", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig03_numeric_distributions")

price_cv = (ekpo.groupby("matnr").price.std() / ekpo.groupby("matnr").price.mean()).dropna()
print(f"Materials: {ekpo.matnr.nunique():,} distinct for {len(ekpo):,} items -> almost every item has its own material number")
print("Item value (€):", ekpo.item_value.describe().round(0).to_dict())
EDA.update(n_materials=int(ekpo.matnr.nunique()), item_value_median=round(ekpo.item_value.median(), 2),
           lead_time_median=float(ekpo.lead_time_days.median()))

# %% [markdown]
# ### 1.6 Events and severity
#
# Severity is only > 1 for the three **problem** event types. Routine events
# (`GOODS_RECEIPT_ON_TIME`, `INVOICE_MATCHED`, `REMINDER_SENT`) always have severity 1.

# %%
events = events.merge(ekko[["ebeln", "bedat"]], on="ebeln", how="left")
events["days_after_po"] = (events["event_ts"] - events["bedat"]).dt.days
events["is_problem"] = events["event_type"].isin(PROBLEM_EVENTS)

ct = pd.crosstab(events.event_type, events.severity)
order = ct.sum(axis=1).sort_values().index
ct = ct.loc[order]

fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
left = np.zeros(len(ct))
for sev in ct.columns:
    axes[0].barh(ct.index, ct[sev], left=left, color=SEV_COLORS[sev], edgecolor="white", linewidth=1.5, height=0.7, label=f"severity {sev}")
    left += ct[sev].values
for i, total in enumerate(ct.sum(axis=1)):
    axes[0].text(total + 20, i, f"{total:,}", va="center", fontsize=9)
axes[0].set_title("Events by type and severity"); axes[0].set_xlabel("events")
axes[0].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, -0.3), fontsize=9)
axes[0].set_xlim(0, ct.sum(axis=1).max() * 1.1)

bins = np.arange(0, 95, 5)
axes[1].hist([events.loc[events.is_problem, "days_after_po"], events.loc[~events.is_problem, "days_after_po"]], bins=bins,
             stacked=True, color=[C_DARK, C_SAGE], edgecolor="white", label=["problem events", "routine events"])
axes[1].set_title("When do events happen?"); axes[1].set_xlabel("days after PO creation"); axes[1].set_ylabel("events")
axes[1].legend(fontsize=9)
fig.suptitle("A third of all events are problems; they arrive 3–75 days after the order — time enough to act if flagged at creation", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig04_events_severity")

ev_per_po = events.groupby("ebeln").size().reindex(ekko.ebeln, fill_value=0)
print("Events per PO:", ev_per_po.value_counts().sort_index().to_dict())
print("Problem-event delay (days after PO): median", events.loc[events.is_problem, "days_after_po"].median())
EDA.update(share_problem_events=round(events.is_problem.mean(), 3),
           problem_event_days_median=float(events.loc[events.is_problem, "days_after_po"].median()),
           share_pos_without_events=round((ev_per_po == 0).mean(), 3))

# %% [markdown]
# ### 1.7 Text fields
#
# `header_text` and `item_text` are a mix of German (~70 %) and English (~30 %) and follow
# templates ("<order type> für <material group> für <purpose>. <optional note>").
# `comment` (event table) is English. Comments describe what happened *after* the order and are
# therefore **not** usable as features for the PO itself (leakage, decision E3).

# %%
def language(s):
    de = s.str.contains(r"[äöüß]|\b(?:für|und|mit|der|die|von|zur)\b", case=False)
    en = s.str.contains(r"\b(?:the|and|for|with|of|due|to)\b", case=False)
    return np.where(de, "German", np.where(en, "English", "English (no stop word)"))

texts = {"header_text": ekko.header_text, "item_text": ekpo.item_text, "comment": events.comment}
lang = pd.DataFrame({k: pd.Series(language(v)).value_counts(normalize=True) for k, v in texts.items()}).fillna(0).T
uniq = pd.Series({k: v.nunique() / len(v) for k, v in texts.items()})
words = pd.Series({k: v.str.split().str.len().median() for k, v in texts.items()})
display(pd.DataFrame({"rows": [len(v) for v in texts.values()], "distinct share": uniq.round(2), "median words": words}, index=texts.keys()).join(lang.round(2)))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
left = np.zeros(len(lang))
lang["English"] = lang.get("English", 0) + lang.pop("English (no stop word)") if "English (no stop word)" in lang else lang.get("English", 0)
for col, c in zip(["German", "English"], [C_DARK, C_SAGE]):
    if col in lang:
        axes[0].barh(lang.index, lang[col], left=left, color=c, edgecolor="white", linewidth=1.5, height=0.6, label=col)
        for i, (l0, v) in enumerate(zip(left, lang[col])):
            if v > 0.06:
                axes[0].text(l0 + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white" if c == C_DARK else C_INK, fontsize=10)
        left += lang[col].values
axes[0].set_title("Language per text field"); axes[0].set_xlim(0, 1)
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axes[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.3)); axes[0].invert_yaxis()

first = ekko.header_text.str.extract(r"^(\S+(?:\s\S+)?)")[0].str.replace(r"\s(von|für|der|for|of)$", "", regex=True)
top = first.value_counts().head(12)[::-1]
axes[1].barh(top.index, top.values, color=C_SAGE, height=0.7)
axes[1].set_title("Most frequent openings of header_text"); axes[1].set_xlabel("POs")
fig.suptitle("Texts are bilingual (DE/EN) and template-based → a multilingual embedding model is needed", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig05_text_fields")
EDA.update(share_german_header=round(float(lang.loc["header_text", "German"]), 3))
