# %% [markdown]
# ### 3.1 Combined PO text (`po_text`)
#
# Every header and item text consists of a **template sentence** – "<order type> of <material>
# for <context>", in German or English – optionally followed by a second sentence, the *note* (2.5).
#
# **Decision E12:** the notes are *not* model input. A few note phrases predict the label almost
# perfectly, which is too good to trust without the customer confirming that texts are never
# edited after problems occur. `po_text` therefore holds only the template parts:
# header template + all item templates. `po_text_full` (with notes) is kept only for the separate
# "if the customer confirms" scenario in Task 5.

# %%
SEED = 42

def template_part(s):
    """First sentence of a PO text, i.e. the template without the optional note."""
    return first_sentence(s.fillna("")).str.strip().str.rstrip(".")

ekpo_sorted = ekpo.sort_values(["ebeln", "ebelp"])
item_tmpl = ekpo_sorted.assign(t=template_part(ekpo_sorted.item_text)).groupby("ebeln").t.agg(list)
item_full = ekpo_sorted.groupby("ebeln").item_text.agg(lambda s: " ".join(s.fillna("")))
hdr_idx = ekko.set_index("ebeln")

texts = pd.DataFrame({"ebeln": feat.ebeln.values})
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
# ### 3.2 Sentence embeddings (decision E5)
#
# The templates are short sentences in two languages, so we use a small **multilingual** sentence
# encoder (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions): a German template and its
# English counterpart land close to each other, which a bag-of-words model cannot do.
#
# Each distinct sentence is embedded once. A PO is represented by its header embedding plus the
# mean of its item embeddings (768 dimensions). Embedding sentence by sentence avoids the
# encoder's 128-token limit, which a long concatenated `po_text` would exceed. The embedding step has no
# trainable parameters; the dimensionality reduction (PCA) is fitted inside each training fold in Task 4.

# %%
from sentence_transformers import SentenceTransformer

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
print("EMB shape:", EMB.shape)
