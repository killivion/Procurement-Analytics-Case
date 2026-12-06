# PO Risk Intelligence – Anforderungen & Plan

Single Source of Truth für Scope, Entscheidungen und Fortschritt. Wird nach jeder Phase aktualisiert.

## 1. Ziel in einem Satz

Ein Frühwarnsystem, das **bei Anlage einer Bestellung (PO)** vorhersagt, ob sie riskant wird, plus ein belastbarer **€-Business-Case** für CFO und CTO.

## 2. Deliverables

| # | Deliverable | Anforderung | Quelle |
|---|---|---|---|
| D1 | Colab-Notebook | Läuft in Colab von oben nach unten: Laden, Features, Preprocessing, Training, Evaluation | README §6 |
| D2 | Slide Deck | 4–6 Folien im Master `20251101_CaseStudy_FDE.pptx`. Inhalt: Problem, Lösung, Design-Entscheidungen und Annahmen, Business Value | README §6 |
| D3 | Präsentation | ~10 min Vortrag, Fragen auch während des Vortrags (Slot 15 min) | Initial Call |

Zeitbudget: ca. 2 Tage. Das Notebook wird vor dem Termin eingereicht.

## 3. Anforderungen aus dem Briefing

- **Tabellen:** LFA1, EKKO, EKPO, PO_EVENTS laden, dokumentieren und joinen.
- **EDA:** PO-Volumen, Lieferanten, Risikoquote, Texte (`header_text`, `item_text`, `comment`), Events und Severity, numerische Verteilungen.
- **Features:** Text per SentenceTransformer, numerische Features (Menge, Wert, Lead Time) und kategoriale Features (Land, Belegart).
- **Modell:** überwachter Klassifikator, 0 = nicht riskant, 1 = riskant. Evaluation mit geeigneten Metriken.
- **Business-Fragen:**
  - Finanzieller Impact
  - Kritische Lieferanten, Materialien und Regionen
  - Risiken und Grenzen

  Alles **auf Basis historischer Daten**.

## 4. Antworten aus dem Initial Call

| Thema | Antwort | Konsequenz |
|---|---|---|
| Synthetische Daten? | Ja | Kein Fachwissen in Zusammenhänge hineinlesen, die es nicht gibt. Signal empirisch suchen. |
| „Kein Event“ | PO lief normal (ggf. nicht abgeschlossen) | Label 0. Zensierung geprüft: Events kommen bis 90 Tage nach `bedat`, Daten reichen bis 19.06.2025, POs bis 31.03.2025. Die Event-Quote je Monat ist konstant bei ~65–70 %, also keine sichtbare Zensierung. |
| `event_type` zuverlässig? | Ja | `event_type` ist Grundlage des Labels. Nicht neu klassifizieren. |
| Was ist „riskant“? | Nicht vorgegeben, eigene Annahme nötig | Eigene, begründete Definition (siehe §5, E1) |
| Wann bewerten? | Dort, wo der Kundennutzen am größten ist | **Bei PO-Anlage** (siehe §5, E2) |
| Mehrsprachigkeit | Mehrsprachiges Embedding-Modell ist sinnvoll | `paraphrase-multilingual-MiniLM-L12-v2` o. ä. |
| KPIs | Frei, das für CTO/CFO wertvollste wählen | € eingesparte Kosten als Leitgröße, ML-Metriken darunter |
| Nur ein Modell? | Offen, im Vortrag ansprechen | Baseline + 1–2 Modelle, Vergleich als Ausblick |
| Tiefe | Oft zu wenig Zeit in die Präsentation investiert, die ist der erste Eindruck | Story früh festlegen, Präsentation erhält eigenes Zeitbudget (≥ 30 %) |
| Publikum | CTO versteht alles, CFO nicht | Jeder wird abgeholt. Glaubwürdig, aber nicht zu tief. Ohne Pitfall-Exkurse. |
| Stand-alone lesbar? | Ja | Folien müssen ohne Sprecher verständlich sein (Aussage-Titel, Zahlen mit Einheit) |

## 5. Design-Entscheidungen

Status-Werte: ✅ entschieden, 🔶 Vorschlag (bestätigen), ❓ offen.

| ID | Entscheidung | Status | Begründung |
|---|---|---|---|
| E1 | **Label:** PO = 1, wenn ≥ 1 Problem-Event (`LATE_DELIVERY`, `QUALITY_ISSUE`, `VENDOR_NOT_RESPONDING`) mit Severity ≥ s auftritt. Default s = 3 (13,2 % riskant), Sensitivität für s = 1…4 berichten. | 🔶 | Die Severity ist nur bei Problem-Events > 1. Mit s ≥ 3 werden kleine Störungen ausgeschlossen, die keine Eskalation rechtfertigen. Endgültige Wahl nach EDA und Business Case. |
| E2 | **Vorhersagezeitpunkt = PO-Anlage (`bedat`).** Features nur aus EKKO, EKPO, LFA1 und der Historie *früherer* POs. | ✅ | Der Nutzen ist hier am größten: Es bleibt Zeit für einen Alternativlieferanten oder Safety Stock. Gleichzeitig wird Leakage ausgeschlossen. |
| E3 | **Event-Kommentare sind kein Feature der Ziel-PO.** Erlaubt ist nur die aggregierte Lieferanten-Historie aus Events, die vor `bedat` lagen. | ✅ | Das Label stammt aus denselben Events. |
| E4 | **Zeitbasierter Split** über `bedat` (z. B. Training bis Nov. 2024, Test Dez. 2024–März 2025). | 🔶 | Entspricht dem echten Einsatz. Ein Zufalls-Split überschätzt die Güte. |
| E5 | **Text:** `header_text` + `item_text` (DE) per Multilingual-SentenceTransformer, dazu eine reduzierte Dimension (PCA) neben den Struktur-Features. | 🔶 | Vom Briefing gefordert. Ob der Text Signal trägt, wird empirisch geprüft (Ablation mit und ohne Text). |
| E6 | **Modelle:** Baseline (Lieferanten-`risk_score` bzw. historische Lieferanten-Quote) → logistische Regression → Gradient Boosting. | 🔶 | Zeigt den Mehrwert gegenüber einer einfachen Regel. Das sind die Fragen, die das Management stellt. |
| E7 | **Metriken:** PR-AUC und ROC-AUC, Recall bei fester Prüfkapazität (Top-k % der POs), dazu ein kostenbasierter Schwellenwert, der direkt den €-Wert ergibt. | 🔶 | Unausgewogene Klassen. Den CFO interessiert der €-Betrag, nicht der F1-Score. |
| E8 | **`risk_score` (LFA1)** verwenden, aber Herkunft als Annahme kennzeichnen (Stammdaten, keine Ableitung aus Vorfällen). | ❓ | Leakage-Risiko, falls er aus Vorfällen berechnet wird. |
| E9 | Wert einer PO = Σ `menge × price` (`price` = Stückpreis). | 🔶 | Annahme, die mit den Daten plausibilisiert wird. |
| E10 | Sprache von Folien und Vortrag | ❓ | Der Master ist auf Englisch. Klären bzw. Englisch als Default. |

## 6. Erste Datenfakten (Schnell-EDA, 04.12.)

- 200 Lieferanten (nur 20 verschiedene Namen, daher `lifnr` als Schlüssel), 5.000 POs (01/2024–03/2025), 15.000 Positionen (1–6 pro PO), 7.407 Events.
- Belegarten: NB 2.979, ZNB 1.014, FO 1.007. 504 POs sind nicht freigegeben. 5 Buchungskreise mit je ~1.000 POs.
- Severity > 1 kommt nur bei Problem-Events vor. Diese verteilen sich auf ~740–780 Events je Typ.
- Riskant-Quote je nach Schwelle: s ≥ 1: 28,5 %, s ≥ 2: 18,2 %, s ≥ 3: 13,2 %, s ≥ 4: 9,5 %.
- Land, Belegart und Freigabe zeigen kaum Unterschied in der Event-Rate. `risk_score` zeigt einen moderaten Effekt.
- Kommentare folgen Templates (1.206 eindeutige auf 7.407 Events).

## 7. Arbeitsplan

| Phase | Inhalt | Output | Zeit |
|---|---|---|---|
| P0 | Setup: Daten-Loader (Supabase + CSV-Fallback), Repo-Struktur, CLAUDE.md | `data/` lokal, nicht committet | ✅ |
| P1 | EDA vollständig, Label-Entscheidung E1 festziehen | EDA-Abschnitt im Notebook, Grafiken in `figures/` | 0,5 T |
| P2 | **Story-Entwurf der Folien** (Aussage-Titel je Folie, Platzhalter-Zahlen) | `presentation/storyline.md` | 0,1 T |
| P3 | PO-Datensatz und Features (Positions-Aggregate, Lead Time, Lieferanten-Historie zeitkorrekt, Embeddings) | Feature-Tabelle, Leakage-Check | 0,4 T |
| P4 | Modelle, Evaluation, Ablation (mit/ohne Text), Feature-Wichtigkeit | Metriken-Tabelle, Grafiken | 0,4 T |
| P5 | Business Case: historische Kosten riskanter POs, Einsparung bei Frühwarnung, Hotspots (Lieferanten/Materialien/Regionen), Grenzen | €-Rechnung mit Formel und Annahmen | 0,3 T |
| P6 | Folien im Master bauen, Vorschau als PNG, Speaker Notes, Probelauf ~10 min | `presentation/*.pptx` | 0,5 T |
| P7 | Notebook in Colab von oben nach unten durchlaufen lassen und einreichen | Finales Notebook | 0,1 T |

## 8. Storyline (Entwurf, Details in P2)

1. **Titel**
2. **Problem & Insight:** Wie viele POs riskant sind, was das kostet und wo es sich konzentriert (Use-Case-Folie des Masters).
3. **Lösung:** Score bei PO-Anlage, Pipeline-Grafik, Design-Entscheidungen (AI-Solution-Folie).
4. **Ergebnis:** Modell schlägt Baseline um X. Bei Prüfung der Top-k % werden Y % der Problem-POs gefunden.
5. **Business Value:** €-Formel mit Annahmen, Hotspots.
6. **Risiken, Grenzen & nächste Schritte:** synthetische Daten, Label-Annahme, Modellvergleich, Monitoring.

## 9. Offene Punkte

- E8 `risk_score` (Herkunft), E10 Sprache.
- Kostenannahmen für den Business Case: Kosten je Verzögerung, Qualitätsproblem bzw. Eskalation. Diese werden begründet angenommen und als Annahme markiert.
- Repo ist **öffentlich**. Vor dem Ablegen der Lösung auf privat stellen.
