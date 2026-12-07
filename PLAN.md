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
| E1 | **Label:** PO = 1, wenn ≥ 1 Problem-Event (`LATE_DELIVERY`, `QUALITY_ISSUE`, `VENDOR_NOT_RESPONDING`) mit Severity ≥ 3 auftritt. 15,4 % riskant (659 von 4.268 POs im Scope). Sensitivität s = 1…5 im Notebook (`fig06`). | ✅ 06.12. | Kleine Störungen (1–2) rechtfertigen keine Eskalation. ≥ 3 ist der natürliche Bruch in den Daten: POs mit Risiko-Hinweis im Text haben genau Severity 3–5, alle anderen fast nur 0–2 (`fig12`). Das Lieferanten-Signal ist bei ≥ 3 schärfer (×2,7 statt ×1,6). |
| E2 | **Vorhersagezeitpunkt = PO-Anlage (`bedat`).** Features nur aus EKKO, EKPO, LFA1 und der Historie *früherer* POs. | ✅ | Der Nutzen ist hier am größten: Es bleibt Zeit für einen Alternativlieferanten oder Safety Stock. Gleichzeitig wird Leakage ausgeschlossen. |
| E3 | **Event-Kommentare sind kein Feature der Ziel-PO.** Erlaubt ist nur die aggregierte Lieferanten-Historie aus Events, die vor `bedat` lagen. | ✅ | Das Label stammt aus denselben Events. |
| E4 | **Zeitbasierter Split + Validierung im Training:** Training Jan–Nov 2024, Test Dez 2024–Mär 2025 (nur einmal, für den Bericht). Feature-Auswahl und Tuning per Expanding-Window-CV im Training; Okt–Nov 2024 als Validierung für die Alarm-Schwelle. | ✅ 07.12. | Entspricht dem echten Einsatz: Jede Validierung liegt zeitlich nach ihren Trainingsdaten. Ein Zufalls-Split überschätzt die Güte. |
| E5 | **Text:** nur der **Vorlagen-Teil** von `header_text` + `item_text` (erster Satz, Hinweis-Satz entfernt) per `paraphrase-multilingual-MiniLM-L12-v2`, PCA nur auf Trainingsdaten gefittet; TF-IDF als klassischer Vergleich. | ✅ 07.12. | Erfüllt den Briefing-Pflichtteil, ohne die ausgeschlossenen Hinweis-Sätze (E12). Erwartung: wenig bis kein Zusatznutzen – wird per Ablation gezeigt. Umsetzung 07.12.: satzweise eingebettet (Kopf + Mittel der Positionen = 768 Dim., umgeht 128-Token-Limit); DE→EN-Übersetzung top-1 75 %, größere Modelle (mpnet, e5-small) nicht besser → MiniLM bleibt. Kontext-Slot der Vorlage ("nach Qualitätsproblemen…") ohne Signal (χ² p = 0,53, Train). |
| E6 | **Modelle:** Baselines `risk_score` allein und Lieferanten-Historie allein → L1/Elastic-Net-Logit → Gradient Boosting; Auswahl per L1 und Permutation Importance in der CV. Keyword-Regel nur im Text-Szenario (E12). | ✅ 07.12. | Zeigt den Mehrwert gegenüber einfachen Regeln ohne Text-Leakage-Risiko. |
| E7 | **Metriken:** Leitgröße **Netto-Nutzen in €** (E14), Schwelle maximiert ihn auf der Validierung. **Alarme nach erwartetem Verlust ranken** (P(riskant) × erwartete Kosten aus PO-Wert, nur Train; 07.12.). Wert-vs.-Kapazitätskurve und Sensitivitätsraster (A9 × Stunden je Warnung) im Notebook 4.6/4.7; Hochrechnung aufs Jahr nur in den Folien, gekennzeichnet. Darunter PR-AUC, ROC-AUC, Recall bei Top-20 %. | ✅ 07.12. | Unausgewogene Klassen; CFO entscheidet nach €, nicht nach F1. |
| E8 | **`risk_score` (LFA1)** als Feature, Herkunft als Annahme gekennzeichnet; Modell zusätzlich ohne ihn berichtet. | ✅ 07.12. (Annahme) | Korreliert mit der Lieferanten-Quote (r = 0,57), ist aber kein Spiegel davon (`fig09`). Falls aus Vorfällen berechnet → Leakage. |
| E9 | Wert einer PO = Σ `menge × price` (`price` = Stückpreis). | ✅ 07.12. (Annahme) | README sagt nur „net price of the item“. |
| E10 | **Folien auf Englisch.** | ✅ 06.12. | Entscheidung des Users; der Master ist englisch. Der Vortrag kann auf Deutsch sein. |
| E11 | **Scope: nur POs mit ≥ 1 Position** (4.268 von 5.000). | ✅ 06.12. | 732 POs haben keine Positionen und kein einziges Event: leere bzw. nie ausgeführte Belege. Mit ihnen lernt das Modell die triviale Regel „keine Positionen = sicher“, und alle Metriken wären aufgebläht. In Produktion werden sie nicht gescort. |
| E12 | **Risiko-Hinweise im PO-Text werden NICHT für die Vorhersage genutzt.** | ✅ 07.12. (geändert) | 20 Hinweis-Sätze erklären 97 % der riskanten POs, jede PO mit Hinweis wurde riskant (`fig12`). Das ist zu stark, um bei Anlage plausibel zu sein; in SAP sind Texte nachträglich änderbar. Leakage-Risiko wiegt schwerer als der Gütegewinn. Kein separates Szenario „falls bestätigt“ (Entscheidung 07.12.): Hinweise gelten als Leakage; Klärung beim Kunden bleibt eine Empfehlung. |
| E13 | **Feature-Vorauswahl** (`results/feature_selection.csv`): ohne Signal (p ≥ 0,05 oder AUC < 0,52) raus; je korrelierter Gruppe (Betrag ρ ≥ 0,7) das verständlichste Merkmal (`po_value`, `lead_time_mean`, `sup_severe_events_90d`); `release_indicator` raus (Freigabe evtl. nach Anlage). Bleiben: `risk_score`, `country`, `supplier_group`, `po_value`, `lead_time_mean`, `lead_time_min`, Lieferanten-Historie (Quote gesamt, je Problemtyp, je Buchungskreis, 90 Tage) + Text-Embeddings. `has_risk_note` nur als Baseline. | ✅ 07.12. | Screening nur auf Trainingsdaten (`results/feature_signals.csv`). `bsart` trotz Briefing-Nennung ohne Signal (p = 0,70) – dokumentiert. |
| E14 | **€-Nutzen mit Severity-Gewichtung** – Formel und alle Annahmen A1–A14 an einer Stelle: **§10**. Netto-Nutzen = vermiedene Kosten erkannter riskanter POs − Prüfkosten aller Warnungen; dazu Anteil am maximal erreichbaren Nutzen und Sensitivität. | ✅ 07.12. (Annahmen) | Konservativ (ohne Produktionsstillstand). Quellen im Logbuch. |


## 6. Erste Datenfakten (Schnell-EDA, 04.12.)

- 200 Lieferanten (nur 20 verschiedene Namen, daher `lifnr` als Schlüssel), 5.000 POs (01/2024–03/2025), 15.000 Positionen (1–6 pro PO), 7.407 Events.
- Belegarten: NB 2.979, ZNB 1.014, FO 1.007. 504 POs sind nicht freigegeben. 5 Buchungskreise mit je ~1.000 POs.
- Severity > 1 kommt nur bei Problem-Events vor. Diese verteilen sich auf ~740–780 Events je Typ.
- Riskant-Quote je nach Schwelle: s ≥ 1: 28,5 %, s ≥ 2: 18,2 %, s ≥ 3: 13,2 %, s ≥ 4: 9,5 %.
- Land, Belegart und Freigabe zeigen kaum Unterschied in der Event-Rate. `risk_score` zeigt einen moderaten Effekt.
- Kommentare folgen Templates (1.206 eindeutige auf 7.407 Events).

### Ergebnisse der EDA (P1, 06.12.) – Zahlen aus `results/eda_summary.json`

- **Korrektur:** 732 POs haben **keine** Positionen (nicht 1–6) und kein Event → aus dem Scope genommen (E11). Im Scope: 4.268 POs, davon 3.122 Training (bis Nov. 2024) und 1.146 Test.
- **Label (E1):** 15,4 % riskant, im Training 15,8 %. Die Monatsquote ist stabil, keine Zensierung (`fig07`).
- **Stärkstes Signal: Risiko-Hinweise im PO-Text.** 19 Sätze, z. B. „Vorlieferung war verspätet …“ oder „supplier operating at capacity limit …“. 97 % der riskanten POs haben einen, alle POs mit Hinweis sind riskant (`fig12`). Annahme E12.
- **Lieferant:** `risk_score` 4–5 hat ~2,7× so viele riskante POs wie 1–2. Die Top 20 % der Lieferanten verursachen 45 % der riskanten POs. Die eigene Vergangenheit eines Lieferanten sagt seine Zukunft aber nur schwach voraus (r = 0,20 zwischen den Halbjahren, `fig09`).
- **Kein Signal:** Land, Belegart, Buchungskreis, Freigabe, PO-Wert, Menge, Lead Time, Anzahl Positionen (`fig08`, `fig10`).
- Texte sind zu 70 % deutsch und zu 30 % englisch, Kommentare englisch (`fig05`). Fast jede Position hat eine eigene Materialnummer (14.970 von 15.000), also gibt es **keine Material-Hotspots** über `matnr`.

**Konsequenzen für P3–P5:**
- Das Modell wird mit Text fast perfekt sein. Deshalb ist die Ablation zentral: nur Struktur, nur Text, beides. Zusätzlich ein Vergleich mit einer einfachen Keyword-Regel als Baseline.
- Story für den Business Case: Die Warnung steht schon in der Bestellung, wird aber nicht systematisch genutzt. Das System liest jeden Text in beiden Sprachen automatisch und priorisiert.
- Restrisiko: 3 % der riskanten POs (28) haben keinen Hinweis. Dort hilft nur das Lieferanten-Signal.

## 7. Arbeitsplan

| Phase | Inhalt | Output | Zeit |
|---|---|---|---|
| P0 | Setup: Daten-Loader (Supabase + CSV-Fallback), Repo-Struktur, CLAUDE.md | `data/` lokal, nicht committet | ✅ |
| P1 | EDA vollständig, Label-Entscheidung E1 festziehen | EDA-Abschnitt im Notebook, Grafiken in `figures/` | ✅ 06.12. |
| P2 | **Story-Entwurf der Folien** – verschoben: nach P5 und nach Rückmeldung des Kunden zu E12 | `presentation/storyline.md` | 0,1 T |
| P3 | PO-Datensatz und Features (Positions-Aggregate, Lead Time, Lieferanten-Historie zeitkorrekt, Embeddings) | Feature-Tabelle, Leakage-Check | ✅ 07.12. Kandidaten, Screening, Vorauswahl (2.5/2.6); `po_text` + Embeddings (3.1/3.2); Preprocessing-Pipeline emb/TF-IDF/ohne Text (4.1). PCA-Dim. wird in P4-CV gewählt. |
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

- E8 `risk_score` (Herkunft).
- E12: Hinweis-Sätze ausgeschlossen. Kundenfrage bleibt sinnvoll: Wann werden PO-Texte geschrieben? Falls bei Anlage, ist das Text-Szenario ein Upside.
- Repo ist **öffentlich**. Vor dem Ablegen der Lösung auf privat stellen.

### 9.1 Verbesserungen / nächste Schritte (für Folie "Next steps")

- **Besseres Text-Modell für DE/EN-Fachbegriffe:** MiniLM findet nur 75 % der DE→EN-Übersetzungen von Vorlagen (Fachbegriffe wie Befestigungselemente/fasteners liegen weit auseinander). Optionen: (a) Texte vor dem Einbetten ins Englische übersetzen (z. B. Opus-MT / DeepL), (b) Encoder auf Kundendaten feinjustieren (supervised, z. B. mit DE/EN-Paaren der Vorlagen oder mit dem Risiko-Label als Ziel), (c) größeres Domänen-/LLM-Embedding. Nutzen erst prüfen, sobald Texte ein echtes Signal tragen (heute: Vorlagen ohne Signal, F11/F13).
- **Ein Modell je Problemtyp** (Verspätung, Qualität, keine Rückmeldung) statt eines gemeinsamen Labels: Treiber können sich unterscheiden, und die Maßnahme hängt vom Typ ab (Expediting vs. Wareneingangsprüfung). Braucht mehr Daten je Typ.
- **Folgeschäden (Bandstillstand, Sonderfracht) bewerten:** heute skaliert der Schaden mit dem (kleinen) PO-Wert, Folgeschäden sind ausgeschlossen (A10). Mit Kundendaten (z. B. Stillstandskosten je Linie, Anteil kritischer Teile) könnte ein fester Folgeschaden je Severity ergänzt werden.
- **Vereinfachung: `n_items` statt PO-Text.** Der Text-Anteil im Modell bildet fast nur die Anzahl der Positionen ab (r = 0,92). Ein Kurztest in der CV (nicht im Notebook) zeigt mit `n_items` statt Text eine mindestens gleich gute Trennschärfe; das Modell wird einfacher und besser erklärbar.

## 10. Business-Case-Annahmen (€-Formel) – die einzige Stelle

Alle Werte sind **Annahmen**, mit Branchenwerten plausibilisiert (Quellen im Logbuch, E14). Das Notebook übernimmt sie 1:1 in **eine** Konfigurations-Zelle (`BUSINESS_ASSUMPTIONS`) und zeigt die Sensitivität.

**Formel je PO** (nur für die Auswertung; die Events sind hier Ergebnis, kein Feature):

```
Kosten(PO)   = Bearbeitung + Folgeschaden + Wertanteil
Bearbeitung  = Stunden[s_max] × Stundensatz
Wertanteil   = min( Σ_t  Anteil[t] × Gewicht[s_t] × PO-Wert ,  Deckel × PO-Wert )
               t = Problemtyp mit Severity ≥ 3, s_t = höchste Severity dieses Typs,
               s_max = höchste Severity der PO
Nutzen       = Σ_(erkannt & riskant) Vermeidbar × Kosten(PO)  −  Anzahl Warnungen × Kosten je Warnung
Kosten je Warnung = (Prüfung + Maßnahme) × Stundensatz;  Warnungen ≤ Kapazität × Anzahl POs
Anteil am Maximum = Nutzen / (Σ_(alle riskanten) Vermeidbar × Kosten(PO) − Anzahl riskante × Kosten je Warnung)
```

| # | Annahme | Wert | Begründung / Anker |
|---|---|---|---|
| A1 | Stundensatz Einkauf (Vollkosten) | 45 €/h | ≈ 55 T€ Brutto operativer Einkäufer (Kloepfel 2025) × 1,25 Arbeitgeber-Nebenkosten / 1.650 Produktivstunden |
| A2 | Prüfung einer gewarnten PO | 0,5 h = 22,50 € | Rückfrage beim Lieferanten, Termin bestätigen |
| A3 | Bearbeitung eines Problems nach Severity 3 / 4 / 5 | 4 / 6 / 10 h | Einkauf + Qualität + Disposition; Severity 5 = Eskalation mit mehreren Abteilungen |
| A4 | Wertanteil Verspätung (`LATE_DELIVERY`) | 10 % des PO-Werts | Vertragsstrafen 1–2 %/Woche (Deckel 10–15 %), Expressaufschläge 25–60 % der Fracht |
| A5 | Wertanteil Qualität (`QUALITY_ISSUE`) | 15 % | Prüfung, Nacharbeit, Ersatzlieferung; Cost of Poor Quality 15–20 % vom Umsatz |
| A6 | Wertanteil keine Rückmeldung (`VENDOR_NOT_RESPONDING`) | 5 % | v. a. Aufwand und Terminrisiko, selten direkter Schaden |
| A7 | Severity-Gewicht des Wertanteils 3 / 4 / 5 | ×1,0 / ×1,5 / ×2,5 | Severity ist eine manuelle Rangskala; 5 steht für Folgeschäden (z. B. Bandstillstand-Gefahr), daher überproportional |
| A8 | Deckel des Wertanteils | 50 % des PO-Werts | Mehrere schwere Probleme kosten nicht mehr als einen großen Teil der Bestellung (Ersatzbeschaffung) |
| A9 | Vermeidbar durch Frühwarnung | 50 % (Sensitivität 25 / 50 / 75 %) | Zeit für Alternativlieferant, Safety Stock, frühes Expediting |
| A10 | Nicht eingerechnet | Produktionsstillstand (Bandstillstand), Umsatzverlust | Konservativ (pauschaler Folgeschaden siehe A14); Disruption-Studien nennen 0,7–5 Mio. $ je *großer* Störung, nicht je PO |
| A11 | PO-Wert | Σ `menge × price` | E9, `price` = Stückpreis |
| A12 | Vorbeugende Maßnahme je Warnung | **Ø 1 h = 45 € über alle Warnungen** (neu 07.12.) | Bestätigt die Prüfung das Risiko, dauert die Maßnahme länger (Expediting, Ersatzlieferant, Wareneingangsprüfung); sonst wenig oder nichts. Ohne Maßnahme kein vermiedener Schaden. Mit A2: 67,50 € je Warnung |
| A13 | Kapazität Einkauf | höchstens 20 % der POs gewarnt (neu 07.12.) | Einkäufer können nicht jede PO prüfen; Schwelle wird unter dieser Grenze €-optimal gewählt |
| A14 | Folgeschaden je riskanter PO (nach höchster Severity) | 3: 0 €, 4: 250 €, 5: 1.000 € (neu 07.12.) | Nacharbeit, Sonderfracht, wartende Fertigung; skaliert nicht mit dem PO-Wert. Kritische Probleme zu fangen ist dadurch mehr wert |
