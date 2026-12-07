# %% [markdown]
# ### 3.1 What is in the texts? Templates and risk notes (training period)
#
# Every header and item text is a **template sentence** – "<order type> of <material> for
# <context>", in German or English – optionally followed by a second sentence, a *note*.
#
# **Words.** Which words in `header_text` + `item_text` go together with risky POs? Words that
# occur in at least 40 training POs, ranked by the risky share of the POs containing them.
#
# **Notes.** Some notes are explicit risk warnings written by the buyer, e.g. "Vorlieferung war
# verspätet, erhöhte Aufmerksamkeit erforderlich." or "supplier operating at capacity limit, risk
# of delay." The second figure lists every distinct note with the risky share of the POs that
# carry it.

# %%
raw_text = (ekko.set_index("ebeln").header_text + " " + ekpo.groupby("ebeln").item_text.agg(" ".join)).reindex(df_po.ebeln)
tokens = raw_text.str.lower().str.findall(r"[a-zäöüß\-]{4,}").apply(set)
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
EDA.update(n_frequent_words=len(wstats), n_words_significant=n_sig)

# %%
def note_of(text):
    parts = text.split(". ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[1].strip() else None

item_notes = ekpo.assign(note=ekpo.item_text.map(note_of)).dropna(subset=["note"])[["ebeln", "note"]]
head_notes = ekko.assign(note=ekko.header_text.map(note_of)).dropna(subset=["note"])[["ebeln", "note"]]
notes = pd.concat([head_notes.assign(field="header"), item_notes.assign(field="item")]).drop_duplicates(["ebeln", "note"])
notes = notes.merge(df_po[["ebeln", "po_risk_label", "is_train"]], on="ebeln")
nstats = notes[notes.is_train].groupby(["note", "field"]).po_risk_label.agg(["sum", "size"]).reset_index()
nstats["rate"] = nstats["sum"] / nstats["size"]
nstats = nstats.sort_values(["rate", "size"])

RISK_NOTES = set(nstats.loc[(nstats.rate >= 0.95) & (nstats["size"] >= 10), "note"])  # derived on training data only
df_po["has_risk_note"] = df_po.ebeln.isin(notes.loc[notes.note.isin(RISK_NOTES), "ebeln"])
train = df_po[df_po.is_train]
cov = pd.crosstab(train.has_risk_note, train.po_risk_label)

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


import json
_ = (RES_DIR / "eda_summary.json").write_text(json.dumps(EDA, indent=2, default=float))  # key numbers of Tasks 1–3

# %% [markdown]
# **Reading.** Single words carry little signal: the few frequent words with a clearly higher
# risky share come from the notes. The notes, however, are almost a perfect predictor: a handful of
# warning phrases (DE + EN) appear on almost all risky POs, and every training PO that carries
# one turned risky.
#
# **Decision E12 – the notes are treated as leakage, not as features.** A signal this clean is
# too good to trust: in SAP, texts can be edited after a problem has occurred, and we cannot see
# *when* a note was written. Until the customer confirms that notes are written at creation,
# the model sees only the template sentences. Clarifying this is the most valuable open question
# (section 6). `has_risk_note` stays only as a keyword-rule reference.

# %% [markdown]
# ### 3.2 Combined PO text (`po_text`)
#
# Following E12, `po_text` holds only the template parts: the header template followed by all
# item templates of the PO. `po_text_full` (with notes) is kept only for reference; it never
# enters a model. A guard checks that no risk-note phrase survives in `po_text`.

# %%
SEED = 42

def first_sentence(s):
    return s.str.split(". ", n=1, regex=False).str[0]

def template_part(s):
    """First sentence of a PO text, i.e. the template without the optional note."""
    return first_sentence(s.fillna("")).str.strip().str.rstrip(".")

ekpo_sorted = ekpo.sort_values(["ebeln", "ebelp"])
item_tmpl = ekpo_sorted.assign(t=template_part(ekpo_sorted.item_text)).groupby("ebeln").t.agg(list)
item_full = ekpo_sorted.groupby("ebeln").item_text.agg(lambda s: " ".join(s.fillna("")))
hdr_idx = ekko.set_index("ebeln")

texts = pd.DataFrame({"ebeln": df_po.ebeln.values})
texts["header"] = texts.ebeln.map(template_part(hdr_idx.header_text))
texts["items"] = texts.ebeln.map(item_tmpl)
texts["po_text"] = texts.header + ". " + texts["items"].str.join("; ")
texts["po_text_full"] = texts.ebeln.map(hdr_idx.header_text.fillna("")) + " " + texts.ebeln.map(item_full)

# leakage guard: no risk-note phrase may survive in the model text
leaks = texts.po_text.str.contains("|".join(map(re.escape, RISK_NOTES)), case=False)
assert not leaks.any(), f"{leaks.sum()} po_text values contain a risk note"
print(f"{len(texts):,} POs; {texts.po_text.nunique():,} distinct po_text values; "
      f"{texts.header.nunique():,} distinct header and {texts['items'].explode().nunique():,} distinct item templates")
display(texts[["po_text"]].head(3).style.set_properties(**{"text-align": "left"}))

# %% [markdown]
# ### 3.3 Text representation: sentence embeddings vs. TF-IDF (decision E5)
#
# The templates are short sentences in two languages, so we use a small **multilingual** sentence
# encoder (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions): a German template and its
# English counterpart land close to each other, which a bag-of-words model cannot do.
#
# Each distinct sentence is embedded once. A PO is represented by its header embedding plus the
# mean of its item embeddings (768 dimensions). Embedding sentence by sentence avoids the
# encoder's 128-token limit, which a long concatenated `po_text` would exceed. The embedding step has no
# trainable parameters; the dimensionality reduction (PCA) is fitted inside each training fold in Task 4.
#
# As a simpler alternative, Task 4 also tries **TF-IDF** on `po_text` (words and word pairs,
# reduced to a few components inside each fold). Both variants compete in the cross-validation.

# %%
import transformers
from sentence_transformers import SentenceTransformer

transformers.utils.logging.disable_progress_bar()  # no "Loading weights" bar in the output

EMB_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
encoder = SentenceTransformer(EMB_MODEL, device="cpu")
sentences = pd.unique(pd.concat([texts.header, texts["items"].explode()]).dropna())
vec = dict(zip(sentences, encoder.encode(list(sentences), batch_size=64, normalize_embeddings=True,
                                         show_progress_bar=False)))
H = np.stack(texts.header.map(vec).values)
I = np.stack(texts["items"].map(lambda ss: np.mean([vec[s] for s in ss], axis=0)).values)
EMB = np.hstack([H, I]).astype(np.float32)
EMB_COLS = [f"emb_h{i}" for i in range(H.shape[1])] + [f"emb_i{i}" for i in range(I.shape[1])]

# sanity check: does a German template find its English translation among 12 candidates?
DE = ["Regellieferung für Befestigungselemente", "Eilversand von Dichtungsringen", "Teillieferung für Kabelsätze",
      "Planlieferung für Steuerungseinheiten", "Nachlieferung von Lagerware", "Standardlieferung für Filterelemente",
      "Eilbestellung von Dichtungen", "Rahmenbestellung für Schmierstoffe",
      "Produktionsrelevante Bestellung von Elektronikbaugruppen", "Langfristige Bestellung von Kunststoffkomponenten",
      "Korrektur der vorherigen Bestellung von Blechteilen", "Neue Bestellung von Hydraulikkomponenten"]
EN = ["Regular delivery for fasteners", "Express shipment of seal rings", "Partial shipment for cable harnesses",
      "Planned delivery for control units", "Follow-up delivery of stock items", "Standard delivery for filter elements",
      "Urgent order for seals", "Release from frame contract for lubricants",
      "Production critical order for electronic assemblies", "Long-term order for plastic components",
      "Updated order for sheet metal parts", "Replacement order for hydraulic components"]
S = encoder.encode(DE, normalize_embeddings=True) @ encoder.encode(EN, normalize_embeddings=True).T
print(f"DE→EN translation found (top-1): {(S.argmax(1) == np.arange(len(DE))).mean():.0%}; "
      f"mean cosine translation {np.diag(S).mean():.2f} vs other pairs {S[~np.eye(len(DE), dtype=bool)].mean():.2f}")
