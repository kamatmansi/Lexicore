"""
ner.py
Named entity extraction for LexiCore.

Spec reference: FR7 - "The system must extract key entities such as party
names, dates, monetary values, and obligations from the contract."
Spec names spaCy or Transformers; this uses spaCy (en_core_web_sm).

DESIGN NOTE (worth knowing for the viva):

spaCy's pretrained model recognises PERSON, ORG, DATE, MONEY, GPE etc. by
pattern - capitalisation, number formats, surrounding context words like
"Ltd" or "effective". No training required, unlike LEGAL-BERT.

"Obligations" is NOT a spaCy entity type - there is no name or amount to
extract from "the Contractor shall indemnify the Client". It is handled
separately: a rule-based scan for obligation verbs (shall, must, will,
agrees to, undertakes to), paired with whichever party is grammatically the
subject of that sentence. This is pattern matching, not NLP understanding -
it will miss obligations phrased unusually and may occasionally attach the
wrong party. That is a stated limitation, not a hidden one.

Entities are extracted per CLAUSE rather than over the whole contract text
at once. Two reasons: it keeps each entity traceable to the clause it came
from (useful for the dashboard), and spaCy's accuracy does not degrade on
shorter inputs the way some models do.
"""

import re
import spacy
from collections import defaultdict

_NLP = None  # lazy-loaded, same pattern as classifier.py's _BERT cache

MODEL_NAME = "en_core_web_sm"

# Entity types spaCy produces, restricted to the ones FR7 asks for.
# (spaCy also tags CARDINAL, ORDINAL, PERCENT, LAW, NORP etc. - dropped
# here because the spec names exactly four categories.)
WANTED_LABELS = {
    "PERSON": "People",
    "ORG":    "Organisations",
    "DATE":   "Dates",
    "MONEY":  "Monetary amounts",
    "GPE":    "Locations",   # geo-political entity: city, state, country -
                              # kept because contracts name governing-law
                              # jurisdictions this way
}

# P43: spaCy's pretrained model was trained on news/web text, where
# capitalised words are usually proper nouns. Contract drafting capitalises
# DEFINED TERMS the same way ("the Services", "the Agreement", "the
# Deliverables"), so the model mistakes them for organisations or people.
# Filtered out by exact match (case-insensitive) rather than fixed - a
# general solution needs a legal-domain NER model, which is out of scope
# here. This is a stated limitation, same class as P25.
_DEFINED_TERM_NOISE = {
    "services", "service", "deliverables", "deliverable", "agreement",
    "schedules", "schedule", "the agreement", "the services",
    "the deliverables", "the schedules", "client", "contractor",
    "the client", "the contractor", "party", "parties", "the parties",
}


_TRAILING_STOPWORDS = {"of", "the", "a", "an", "and", "or", "in", "to", "for"}


def _is_noise(label, text):
    """
    True if this entity is a false positive, for one of several distinct
    reasons found by inspecting real output (P43):

    - a known defined term ("Services", "the Agreement")
    - a schedule/exhibit reference ("Schedule A.") - not a person
    - a clause heading glued to a party name ("Termination The Client") -
      a side-effect of P39 (segmenter merges headings into clause bodies)
      leaking into entity extraction
    - a fragment cut off mid-phrase, recognisable because it ends on a
      stopword ("the State of") or starts with stray punctuation from
      tokenizing "(3)" as "3)"
    - a "date" with no digit in it ("the day") - a timing phrase, not a date
    """
    raw = text.strip()
    clean = raw.strip('."').lower()

    if clean in _DEFINED_TERM_NOISE:
        return True

    # Schedule/Exhibit/Annexure references: "Schedule A.", "Exhibit 2"
    if re.match(r'^(schedule|exhibit|annexure|appendix)\s+[a-z0-9]+\.?$',
               clean, re.I):
        return True

    # Mid-quote fragment: sentence splitter broke inside a quoted term
    if re.match(r'^(the\s+)?[a-z]+\.\s*["\x27]', raw, re.I):
        return True

    # Heading glued to a party name (P39 leaking into NER): the entity is
    # longer than just the party reference and ENDS with one, e.g.
    # "Termination The Client" ending in "the client".
    for noise_term in _DEFINED_TERM_NOISE:
        if clean != noise_term and clean.endswith(" " + noise_term):
            return True

    # Stray punctuation from tokenizing "(3)" as "3)"
    if re.match(r'^\d+\)', raw):
        return True

    # Fragment cut off mid-phrase: ends on a stopword
    last_word = re.sub(r'[^\w]', '', clean.split()[-1]) if clean.split() else ""
    if last_word in _TRAILING_STOPWORDS:
        return True

    if label == "DATE" and not re.search(r'\d', raw):
        return True

    return False

_OBLIGATION_VERBS = re.compile(
    r"\b(shall|must|will|agrees? to|undertakes? to|is required to|"
    r"shall not|must not)\b", re.I
)

_PARTY_PATTERN = re.compile(
    r"\b(the\s+)?(Contractor|Client|Employer|Employee|Principal|"
    r"Service Provider|Company|Party|Disclosing Party|Receiving Party)\b",
    re.I
)


def load_model():
    """
    Loads en_core_web_sm once and caches it.

    If this raises OSError, the model has not been downloaded - run:
        python -m spacy download en_core_web_sm
    once, separately from pip install. spaCy ships the library; the
    trained model is a separate download, which is a common first-run trap.
    """
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load(MODEL_NAME)
        except OSError as e:
            raise OSError(
                f"spaCy model '{MODEL_NAME}' not found. Run:\n"
                f"    python -m spacy download {MODEL_NAME}\n"
                f"(this is separate from 'pip install spacy')"
            ) from e
    return _NLP


def _extract_obligations(text):
    """
    Rule-based obligation detection - no entity type for this exists.

    Splits on sentence boundaries, keeps sentences containing an obligation
    verb, and records which named party (if any) the sentence mentions.
    """
    sentences = re.split(r"(?<=[.;])\s+", text)
    out = []

    for sent in sentences:
        if not _OBLIGATION_VERBS.search(sent):
            continue

        party_match = _PARTY_PATTERN.search(sent)
        party = party_match.group(2) if party_match else None

        snippet = sent.strip()
        if len(snippet) > 200:
            snippet = snippet[:200].rsplit(" ", 1)[0] + "..."

        out.append({"party": party, "text": snippet})

    return out


def extract_from_clause(clause_text):
    """
    Takes one clause's text.
    Returns {PERSON: [...], ORG: [...], DATE: [...], MONEY: [...],
             GPE: [...], OBLIGATIONS: [...]}
    Empty categories are omitted.
    """
    nlp = load_model()
    doc = nlp(clause_text)

    found = defaultdict(set)   # set() de-duplicates repeats within a clause
    for ent in doc.ents:
        if ent.label_ in WANTED_LABELS and not _is_noise(ent.label_, ent.text):
            found[ent.label_].add(ent.text.strip())

    result = {label: sorted(vals) for label, vals in found.items()}

    obligations = _extract_obligations(clause_text)
    if obligations:
        result["OBLIGATIONS"] = obligations

    return result


def extract_from_contract(scored_clauses):
    """
    Takes the output of risk_scorer.score_clauses() - a list of
    {clause_text, clause_type, risk_level, ...} dicts.

    Returns a contract-level summary:
        {
          "PERSON": [{"text": ..., "clause_index": ...}, ...],
          "ORG":    [...],
          "DATE":   [...],
          "MONEY":  [...],
          "GPE":    [...],
          "OBLIGATIONS": [{"party": ..., "text": ..., "clause_index": ...}]
        }

    Each entity records which clause it came from, so the dashboard can
    link an extracted name or date back to its source.
    """
    nlp = load_model()
    collected = defaultdict(list)
    seen_text = defaultdict(set)   # de-dupe identical entities across clauses

    for i, c in enumerate(scored_clauses):
        doc = nlp(c["clause_text"])

        for ent in doc.ents:
            if ent.label_ not in WANTED_LABELS:
                continue
            if _is_noise(ent.label_, ent.text):
                continue
            text = ent.text.strip()
            key = text.lower()
            if key in seen_text[ent.label_]:
                continue
            seen_text[ent.label_].add(key)
            collected[ent.label_].append({
                "text": text,
                "clause_index": i,
            })

        for ob in _extract_obligations(c["clause_text"]):
            collected["OBLIGATIONS"].append({
                "party": ob["party"],
                "text": ob["text"],
                "clause_index": i,
            })

    return dict(collected)


def format_text(entities, labels=WANTED_LABELS):
    """
    Renders extracted entities as plain text, for CLI output or export.
    """
    out = ["EXTRACTED ENTITIES", "=" * 60]

    for code, heading in labels.items():
        items = entities.get(code, [])
        if not items:
            continue
        out.append(f"\n{heading} ({len(items)})")
        out.append("-" * 60)
        for item in items:
            out.append(f"  - {item['text']}  (clause {item['clause_index'] + 1})")

    obligations = entities.get("OBLIGATIONS", [])
    if obligations:
        out.append(f"\nObligations found ({len(obligations)})")
        out.append("-" * 60)
        for ob in obligations:
            who = ob["party"] or "unspecified party"
            out.append(f"  - [{who}] {ob['text']}  "
                       f"(clause {ob['clause_index'] + 1})")

    if len(out) == 2:
        out.append("\nNo entities were identified in this contract.")

    return "\n".join(out)


# ── TEST ────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from segmenter import segment_pdf
    from classifier import classify_clauses
    from risk_scorer import score_clauses

    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/adversarial_test.pdf"

    clauses = segment_pdf(pdf)
    scored = score_clauses(classify_clauses(clauses))

    entities = extract_from_contract(scored)
    print()
    print(format_text(entities))