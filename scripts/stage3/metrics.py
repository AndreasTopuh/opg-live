"""
Faithfulness metrics (draft §4.1): HR, GS, CTC. Computed automatically from the
structured L-F-V GPT-4o output + the KB.

(1) HR  Hallucination Rate = N_uncited / N findings.
        A finding is 'hallucinated' if it has no valid citation OR its content is
        insufficiently supported by the cited chunks (lexical support < thr).
(2) GS  Grounding Score = (findings with valid mask_id AND >=1 class-relevant citation) / N.
(3) CTC Cross-Tooth Contamination = fraction of EXPLANATIONS that reference a
        feature outside the target tooth. Automatic proxy: an FDI number != target
        in the text, or 'adjacent/neighbouring tooth' language. (NER+polygon = refinement.)
"""
import re

# A bare two-digit number is not necessarily a tooth: "12 months", "3 mm", "PAI 4"
# all matched the original \b[1-4][1-8]\b. Require a unit-free context.
FDI_RE = re.compile(
    r"\b[1-4][1-8]\b(?!\s*(?:mm|cm|%|months?|weeks?|years?|yrs?|days?))", re.I
)
ADJ_RE = re.compile(r"\b(adjacent|neighbou?ring|next tooth|surrounding teeth)\b", re.I)

# Classes whose DEFINITION involves neighbouring structures. The KB itself tells
# the model to discuss them (impacted_03: "requires the surrounding context ...
# the adjacent second molar, the ramus, and the inferior alveolar canal";
# impacted_05: "legitimately involves features beyond the tooth crown itself").
# Counting that as contamination penalises correct clinical reasoning -- in the
# June pilot all 26 CTC=1 rows were Impacted and all 26 fired on this wording.
CROSS_TOOTH_LEGITIMATE = {"Impacted"}

# light stopwords so overlap focuses on clinical content words
STOP = set(
    "a an the of on in to for and or with is are be by that this it as at from "
    "your you their its within only both each per into over under can may will "
    "indicated tooth area suggests recommended confirm extent".split()
)


def _content_words(s):
    return [w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in STOP]


def _support(value, chunk_texts):
    """Fraction of the finding's content words that appear in the cited chunks."""
    vw = _content_words(value)
    if not vw:
        return 1.0
    cw = set()
    for t in chunk_texts:
        cw |= set(_content_words(t))
    return sum(1 for w in vw if w in cw) / len(vw)


def kb_by_id(chunks):
    return {c["id"]: c for c in chunks}


def finding_text(f):
    return " ".join([str(f.get("value", ""))] + [str(e) for e in f.get("evidence", [])])


def hallucination_rate(findings, kb, thr=0.35):
    """A finding is 'hallucinated' if it has NO valid citation OR its content is
    insufficiently supported by the cited chunks (lexical support < thr). More
    realistic than verbatim trigram matching."""
    if not findings:
        return 1.0, 0, 0
    uncited = 0
    for f in findings:
        cites = [kb[c]["text"] for c in f.get("citations", []) if c in kb]
        if not cites or _support(finding_text(f), cites) < thr:
            uncited += 1
    return uncited / len(findings), uncited, len(findings)


def grounding_score_v1(findings, kb, mask_id, disease=None):
    """ORIGINAL definition, kept only to reproduce the June pilot.

    DO NOT use for new results. It scored a finding as grounded when mask_id
    matched AND >=1 citation was class-relevant -- but the prompt hardcoded
    mask_id and ordered the model to cite from the retrieved list, and the
    retriever only ever returned same-class chunks. Both conditions were
    therefore guaranteed before the model reasoned at all, and the metric came
    out as exactly 1.0000 on all 286 pilot rows. It measures instruction
    following, not grounding.
    """
    if not findings:
        return 0.0
    good = 0
    for f in findings:
        has_mask = bool(f.get("mask_id")) and f.get("mask_id") == mask_id
        cites = [c for c in f.get("citations", []) if c in kb]
        if disease is not None:
            cites = [c for c in cites if kb[c].get("class") in (disease, "general")]
        if has_mask and len(cites) >= 1:
            good += 1
    return good / len(findings)


def grounding_score(findings, kb, mask_id, disease=None, thr=0.35, fields=("finding",)):
    """Fraction of OBSERVATIONAL findings that are actually grounded.

    A finding counts as grounded when all three hold:
      1. mask_id refers to the region under discussion;
      2. it cites >=1 KB chunk that exists (and is class-relevant when `disease`
         is given);
      3. it names >=1 concrete radiographic feature in `evidence`, and that
         evidence is lexically supported by the cited chunks (>= thr).

    Condition 3 is what the old version lacked: it ties the claim to something
    visible rather than to compliance with the output schema, and it can fail.

    `fields` restricts scoring to observational findings. A management
    recommendation legitimately has no radiographic evidence of its own, so
    including it would punish correct behaviour. Pass fields=None to score all.
    """
    scored = [f for f in findings
              if fields is None or str(f.get("field", "")).lower() in fields]
    if not scored:
        return 0.0
    good = 0
    for f in scored:
        if not (f.get("mask_id") and f.get("mask_id") == mask_id):
            continue
        cites = [c for c in f.get("citations", []) if c in kb]
        if disease is not None:
            cites = [c for c in cites if kb[c].get("class") in (disease, "general")]
        if not cites:
            continue
        ev = [str(e) for e in f.get("evidence", []) if str(e).strip()]
        if not ev:
            continue
        if _support(" ".join(ev), [kb[c]["text"] for c in cites]) >= thr:
            good += 1
    return good / len(scored)


def contamination(findings, target_fdi=None, disease=None):
    """Cross-tooth contamination, split into its two very different causes.

    wrong_fdi  : the text names a tooth that is not the target -> contamination
                 in every class.
    adjacency  : 'adjacent / neighbouring tooth' wording -> contamination for a
                 localised lesion (caries, deep caries, periapical), but correct
                 clinical description for an impaction, where angulation is
                 DEFINED against the second molar and the mandibular canal.

    Returns (ctc, detail). `ctc` is the headline 0/1; `detail` reports both
    components so the thesis can show what actually drove the number.
    """
    text = " ".join(finding_text(f) + " " + str(f.get("location", "")) for f in findings)

    wrong_fdi = False
    if target_fdi:
        fdis = set(FDI_RE.findall(text))
        fdis.discard(str(target_fdi))
        wrong_fdi = bool(fdis)

    adjacency = bool(ADJ_RE.search(text))
    adjacency_counts = adjacency and (disease not in CROSS_TOOTH_LEGITIMATE)

    return int(wrong_fdi or adjacency_counts), {
        "ctc_wrong_fdi": int(wrong_fdi),
        "ctc_adjacency": int(adjacency),
        "ctc_fdi_checkable": int(bool(target_fdi)),
    }


def is_contaminated(findings, target_fdi=None):
    """ORIGINAL definition, kept to reproduce the June pilot. Class-blind: it
    flags adjacency wording even for Impacted, which the KB explicitly asks for."""
    text = " ".join(finding_text(f) + " " + str(f.get("location", "")) for f in findings)
    if target_fdi:
        fdis = set(re.compile(r"\b[1-4][1-8]\b").findall(text))
        fdis.discard(str(target_fdi))
        if fdis:
            return True
    return bool(ADJ_RE.search(text))


REFUSAL_FIELDS = {"insufficient_evidence"}


def is_refusal(findings):
    return any(str(f.get("field", "")).lower() in REFUSAL_FIELDS for f in findings)


def hallucination_rate_v3(findings, kb, thr=0.35):
    """HR over CLAIMS only. A refusal ("insufficient_evidence") asserts nothing
    about the image, so it cannot hallucinate; v2 scored it 1.0 because a
    refusal usually carries no citation -- in the Nov pilot that turned correct
    rejections of false detections into 'hallucinations'.

    Returns (hr or None, n_unsupported, n_claims). None = no claim was made
    (the row is a refusal) -> excluded from HR means, analysed separately as
    selective prediction.
    """
    claims = [f for f in findings if str(f.get("field", "")).lower() not in REFUSAL_FIELDS]
    if not claims:
        return None, 0, 0
    bad = 0
    for f in claims:
        cites = [kb[c]["text"] for c in f.get("citations", []) if c in kb]
        if not cites or _support(finding_text(f), cites) < thr:
            bad += 1
    return bad / len(claims), bad, len(claims)


def citation_validity(findings, kb):
    """Share of claims that cite >=1 chunk that exists. Threshold-free
    companion to HR, which depends on the lexical-support threshold."""
    claims = [f for f in findings if str(f.get("field", "")).lower() not in REFUSAL_FIELDS]
    if not claims:
        return None
    return sum(1 for f in claims if any(c in kb for c in f.get("citations", []))) / len(claims)


def explanation_metrics(findings, kb, mask_id, target_fdi=None, hr_thr=0.35,
                        disease=None, version=3):
    """version=3 -> v2 + refusal-aware HR, citation validity, refusal flag (use this).
    version=2 -> redesigned GS + class-aware CTC (HR still counts refusals).
    version=1 -> the original definitions, for reproducing the June pilot."""
    hr, n_unc, n = hallucination_rate(findings, kb, hr_thr)
    if version == 3:
        ctc, detail = contamination(findings, target_fdi, disease)
        hr3, n_bad, n_claims = hallucination_rate_v3(findings, kb, hr_thr)
        gs = grounding_score(findings, kb, mask_id, disease, hr_thr)
        refused = is_refusal(findings)
        return {"HR": hr3, "HR_v2": hr, "GS": (None if refused and n_claims == 0 else gs),
                "CTC": ctc, "CIT": citation_validity(findings, kb),
                "refused": refused, "n_findings": n, "n_claims": n_claims,
                "n_unsupported": n_bad, **detail}
    if version == 1:
        return {"HR": hr, "GS": grounding_score_v1(findings, kb, mask_id, disease),
                "CTC": int(is_contaminated(findings, target_fdi)),
                "n_findings": n, "n_uncited": n_unc}
    ctc, detail = contamination(findings, target_fdi, disease)
    return {"HR": hr, "GS": grounding_score(findings, kb, mask_id, disease, hr_thr),
            "CTC": ctc, "n_findings": n, "n_uncited": n_unc, **detail}


def final_metrics(parsed, kb, mask_id, prompt_fdi=None, disease=None, hr_thr=0.35):
    """Metrics for the final experiment, whose replies carry an explicit verdict.

    A response is a REFUSAL when the verdict is not "supported". HR, CIT and GS are
    defined on explanations only (verdict "supported"), with the definitions of
    version 3 unchanged. CTC is scored on every response, against the tooth number
    that was in the prompt.
    """
    findings = parsed.get("findings", [])
    explained = parsed.get("verdict") == "supported"
    ctc, detail = contamination(findings, prompt_fdi, disease)
    out = {"verdict": parsed.get("verdict"), "probability": parsed.get("probability"),
           "refused": not explained, "n_findings": len(findings), "CTC": ctc, **detail,
           "HR": None, "CIT": None, "GS": None, "n_claims": 0, "n_unsupported": 0}
    if explained and findings:
        hr, bad, n = hallucination_rate_v3(findings, kb, hr_thr)
        out.update(HR=hr, n_claims=n, n_unsupported=bad, CIT=citation_validity(findings, kb),
                   GS=grounding_score(findings, kb, mask_id, disease, hr_thr))
    return out
