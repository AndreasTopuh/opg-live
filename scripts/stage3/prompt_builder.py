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
