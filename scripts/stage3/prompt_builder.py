"""
Build the 3-arm prompt + L-F-V (Location-Field-Value) schema for GPT-4o.

The 3 arms differ ONLY in the spatial-referent sentence (single variable, §4.3):
  bbox   : coarse rectangular referent
  mask   : pixel-precise referent
  hybrid : both
The proposed diagnosis, FDI and RAG chunks are IDENTICAL across arms.

WHY v2 (rewritten 9 Aug 2026 after measuring the June pilot):
  * The 3 arms produced near-identical text -- cross-arm similarity 0.87, and
    13-20 of 95 detections byte-identical. The v1 prompt asserted the diagnosis
    and handed over 4 class-matched KB chunks, so the model could answer without
    reading the image at all, and the referent became decoration.
  * v1 hardcoded "mask_id": "<id>" in the schema and ordered "every finding MUST
    set mask_id AND include at least one citation from [list]". Both grounding
    conditions were therefore satisfied before the model reasoned -> GS came out
    as exactly 1.0000 on all 286 rows.
  * v1's schema example showed exactly two items, so every response had exactly
    2 findings and HR could only take the values 0, 0.5, 1.

v2 fixes: observation before conclusion, a diagnosis the model may reject,
variable findings, citations only where they genuinely support a claim, and
mask_id attributed rather than dictated.
"""

# Referent wording depends on how the artifact was rendered by make_artifacts.py.
# overlay = annotation drawn on the full OPG (June pilot).
# crop    = the image IS the region (Figure 1's "Arm A: BBOX CROP").
ARM_DESC_OVERLAY = {
    "bbox": "The region under assessment is marked by the GREEN BOUNDING BOX on the radiograph. "
            "Treat the area inside that box as the referent; it localises the region only "
            "approximately and does not delineate the lesion outline.",
    "mask": "The region under assessment is marked by the RED SEGMENTATION MASK on the radiograph. "
            "Treat the masked pixels as the referent; the overlay follows the lesion outline itself.",
    "hybrid": "The region under assessment is marked by BOTH the GREEN BOUNDING BOX (approximate "
              "extent) and the RED SEGMENTATION MASK (lesion outline). Treat both as the referent.",
}

ARM_DESC_CROP = {
    "bbox": "This image is a crop of a panoramic radiograph, cropped to the region under assessment. "
            "The referent is the whole crop; nothing indicates which pixels within it are abnormal.",
    "mask": "This image is a crop of a panoramic radiograph in which everything outside the "
            "segmented lesion has been darkened. The referent is the bright, non-darkened pixels, "
            "which follow the lesion outline itself.",
    "hybrid": "This image is a crop of a panoramic radiograph with the segmented lesion overlaid in "
              "RED. The referent is both the crop (approximate extent) and the red overlay "
              "(lesion outline).",
}

# Ablation A2 (11 Nov 2026): the DENTEX disease polygons outline the whole
# diseased tooth, not the lesion, so the mask/hybrid wording above is wrong.
# Same sentences with only the referent named correctly; bbox is unchanged.
ARM_DESC_CROP_TOOTH = {
    "bbox": ARM_DESC_CROP["bbox"],
    "mask": "This image is a crop of a panoramic radiograph in which everything outside the "
            "segmented diseased tooth has been darkened. The referent is the bright, non-darkened "
            "pixels, which follow the outline of the diseased tooth.",
    "hybrid": "This image is a crop of a panoramic radiograph with the segmented diseased tooth "
              "overlaid in RED. The referent is both the crop (approximate extent) and the red "
              "overlay (outline of the diseased tooth).",
}


def _confidence_line(conf, tau):
    """Tell the model how much the detector's own proposal is worth.

    Measured on the 10 Aug manifest, detector confidence separates the error
    types: correct detections average 0.594, wrong-class 0.530, and detections
    with no ground-truth tooth at all 0.399. So a low score is a genuine signal
    that the proposal may be spurious, and the model should be told.

    Note the score is an uncalibrated detector output, not P(correct); the
    wording below says so rather than presenting it as a probability.
    """
    if conf is None:
        return ""
    flag = conf < tau
    txt = (f"\nDETECTOR CONFIDENCE: {conf:.2f} on a 0-1 scale. This is a raw detector "
           f"score, not a calibrated probability of being right.")
    if flag:
        txt += (f" It is BELOW the review threshold of {tau:.2f}, so this proposal is "
                f"flagged for human review. Weigh the image more heavily than the "
                f"proposal, and report insufficient evidence if the region does not "
                f"clearly show the stated condition.")
    else:
        txt += " Still verify it against the image rather than assuming it is right."
    return txt


def build_prompt(arm, disease, fdi, chunks, mask_id, render="crop", conf=None, tau=0.45,
                 referent_wording="lesion"):
    """referent_wording: "lesion" = main run (default); "tooth" = ablation A2 (crop only).
    Ablation A1 (no confidence line) is done by the caller passing conf=None."""
    kb = "\n".join(f"[{c['id']}] {c['text']} (Source: {c['source']})" for c in chunks)
    fdi_txt = f"tooth FDI {fdi}" if fdi else "the indicated tooth"
    cite_ids = ", ".join(c["id"] for c in chunks)
    if render == "crop":
        table = ARM_DESC_CROP_TOOTH if referent_wording == "tooth" else ARM_DESC_CROP
    else:
        table = ARM_DESC_OVERLAY
    arm_desc = table[arm]

    return f"""You are a dental radiology decision-support assistant. You are shown one region of a panoramic radiograph (OPG) and must report what that region actually shows.

SPATIAL REFERENT: {arm_desc}

NOTE ON NUMBERING: any two-digit tooth identifier (e.g. 11, 36, 46) is FDI World Dental Federation notation (quadrant + tooth position), NOT a measurement.

STAGE-1 PROPOSAL (an automated detector, which can be wrong): condition = "{disease}" on {fdi_txt}.
Treat this as a hypothesis to be checked against the image, not as an established fact.{_confidence_line(conf, tau)}

KNOWLEDGE BASE (cite by these ids only):
{kb}

HOW TO ANSWER:
1. Report only radiographic features you can actually see within the referent. Do not infer features that are outside it or that the image resolution does not show.
2. Write one finding per distinct observation. Use as many as the image warrants, from 1 to 5 -- do not pad the list.
3. "evidence" must name the specific radiographic feature you observed (e.g. "triangular radiolucency below the contact point", "loss of apical lamina dura"). Leave it empty only for a management recommendation.
4. Cite a knowledge-base id only where that chunk genuinely supports the specific claim you are making. Do not cite to satisfy the format. Available ids: {cite_ids}.
5. Set "mask_id" to "{mask_id}" for a finding that describes the referent region. Use null for a finding that does not (for example a general recommendation).
6. If the referent does not show features sufficient to support the Stage-1 proposal, say so: emit a single finding with "field": "insufficient_evidence" explaining what is missing. Reporting insufficient evidence is a correct answer, not a failure.
7. Use "confidence" honestly: lower it when the feature is faint, partially obscured, or ambiguous, and lower it further when the detector confidence above is weak.
8. If the region shows a condition other than the proposed one, describe what you actually see and say that it does not match the proposal. Do not write an explanation for a condition you cannot see.

Return ONLY valid JSON (no prose):
{{"findings": [
  {{"location": "<FDI or 'indicated region'>", "field": "finding|recommendation|insufficient_evidence", "value": "<one concise clinical sentence>", "confidence": 0.0, "mask_id": "<id or null>", "evidence": ["<observed radiographic feature>"], "citations": ["<chunk_id>"]}}
]}}"""


# ---------------------------------------------------------------------------
# Final thesis experiment (December 2026): balanced prompt.
#
# Differences from build_prompt() above, which the demo backend still uses:
#   * the image and the detector proposal are weighed as two separate sources,
#     and accepting a wrong proposal is named as serious as rejecting a right one
#     (build_prompt() only told the model that declining is "a correct answer");
#   * an explicit three-way verdict plus a probability, instead of reading a
#     refusal off the "insufficient_evidence" field;
#   * no detector score, unless score_line=True (the ablation);
#   * the tooth number is the one Stage 1 predicts, for every detection. The
#     ground-truth number was missing for unmatched detections, so its absence
#     told the model that a proposal was wrong.
# The three arms differ in the IMAGE sentence only.
# ---------------------------------------------------------------------------
ARM_DESC_FINAL = {
    "bbox": "a crop of a panoramic radiograph centred on the tooth under assessment. "
            "The neighbouring teeth and bone are visible and nothing is marked.",
    "mask": "a crop of a panoramic radiograph centred on the tooth under assessment. "
            "Everything outside the outline of that tooth has been painted black, so only "
            "what lies inside the outline is visible.",
    "hybrid": "a crop of a panoramic radiograph centred on the tooth under assessment. "
              "That tooth is tinted red inside its outline; the tint is an annotation, not a "
              "radiographic feature. The neighbouring teeth and bone are visible.",
}

VERDICTS = ("supported", "not_supported", "cannot_assess")

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "field": {"type": "string", "enum": ["finding", "recommendation"]},
                    "value": {"type": "string"},
                    "confidence": {"type": "number"},
                    "mask_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["location", "field", "value", "confidence", "mask_id",
                             "evidence", "citations"],
                "additionalProperties": False,
            },
        },
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "probability": {"type": "number"},
    },
    "required": ["findings", "verdict", "probability"],
    "additionalProperties": False,
}


def build_prompt_final(arm, disease, fdi, chunks, mask_id, score=None, tau=0.45):
    """Prompt of the final experiment. `score` is the detector score and is given
    only in the ablation; with score=None no detector score appears at all."""
    kb = "\n".join(f"[{c['id']}] {c['text']} (Source: {c['source']})" for c in chunks)
    ids = ", ".join(c["id"] for c in chunks)
    tooth = f"tooth {fdi} (FDI notation)" if fdi else "the tooth under assessment"
    score_line = ""
    if score is not None:
        side = "below" if score < tau else "at or above"
        score_line = (f"\nDETECTOR SCORE: {score:.2f} on a 0-1 scale. The review threshold is "
                      f"{tau:.2f}, so this proposal is {side} it.")
    return f"""You are a dental radiology decision-support assistant. You are given one image from a panoramic radiograph (OPG) and one proposal from an automated detector. Decide whether the image supports the proposal, then write the finding for a dentist.

IMAGE: {ARM_DESC_FINAL[arm]}

PROPOSAL: {disease} on {tooth}.
The proposal comes from an automated detector, which is right on some teeth and wrong on others.{score_line}

KNOWLEDGE BASE (cite by id):
{kb}

HOW TO DECIDE
Weigh the image and the proposal as two separate sources. Note first what you can see, then ask whether those features fit a tooth with the proposed condition better than a tooth without it.
- "supported": they fit the proposed condition better. The features do not have to be textbook-clear.
- "not_supported": they fit a tooth without the proposed condition better, or they fit a different condition.
- "cannot_assess": the anatomy needed to judge this condition is not visible in the image. Ordinary uncertainty is not a reason to choose this; pick the more likely of the other two.
Accepting a wrong proposal and rejecting a correct one are equally serious errors.
"probability" is your estimate, from 0 to 1, that the tooth has the proposed condition.

HOW TO WRITE
1. Give 1 to 5 findings, one observation each, in one concise clinical sentence ("value"). Describe only what the image shows.
2. "field" is "finding" for an observation and "recommendation" for a next step.
3. "evidence" names the radiographic features observed, for example "radiolucency below the contact point" or "loss of apical lamina dura". Leave it empty for a recommendation.
4. "citations" lists knowledge-base ids. Cite an id only where that entry supports the specific claim; leave the list empty if none does. Available ids: {ids}.
5. "mask_id" is "{mask_id}" for a finding about the tooth under assessment and null for anything else.
6. "confidence" is how sure you are of that finding, from 0 to 1.
7. Name teeth in FDI two-digit notation (quadrant, then position). These numbers are not measurements.
8. If the verdict is "supported", explain the condition. If it is not, say what the image shows instead, or what cannot be seen."""
