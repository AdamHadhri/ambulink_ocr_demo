import os
# Bypass slow network connectivity checks since models are already cached locally
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2
import json
import re
import numpy as np
from difflib import SequenceMatcher
from paddleocr import PaddleOCR
from generate_docs import GROUND_TRUTH

# Initialize French and Arabic OCR engines (PaddleOCR v3 syntax)
# Disable textline_orientation to prevent short Arabic/digit fragments (e.g. "42") from being flipped 180°
ocr_fr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    lang='fr'
)
ocr_ar = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    text_det_unclip_ratio=1.45,
    lang='ar'
)

def estimate_skew_angle(gray):
    """Estimate skew angle from interior text only (ignores outer border)."""
    h, w = gray.shape[:2]
    # Crop out the outer 8% margin where the rotated gray background sits
    margin_y, margin_x = int(h * 0.08), int(w * 0.08)
    roi = gray[margin_y:h - margin_y, margin_x:w - margin_x]

    thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Connect nearby letters into horizontal text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Keep only wide, line-like text boxes
        if cw > 40 and ch > 8 and cw > ch * 1.5:
            rect = cv2.minAreaRect(cnt)
            angle = rect[-1]
            # OpenCV >= 4.5.1 returns angle in (0, 90]
            if angle > 45:
                angle -= 90
            if -15 < angle < 15:
                angles.append(angle)

    return float(np.median(angles)) if angles else 0.0


def preprocess_image(image_path):
    """Deskews tilted photos without clipping and upscales for OCR."""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Estimate skew angle from interior text lines
    angle = estimate_skew_angle(gray)

    # 2. Rotate only if skew is meaningful, expanding canvas to avoid clipping
    if 0.2 < abs(angle) < 15:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])
        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)
        M[0, 2] += (new_w / 2) - w / 2
        M[1, 2] += (new_h / 2) - h / 2
        deskewed = cv2.warpAffine(
            img, M, (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
    else:
        deskewed = img

    # 3. Gentle lighting normalization (avoid harsh CLAHE on Arabic)
    lab = cv2.cvtColor(deskewed, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # 4. Upscale 2x so small digits and Arabic dots are crisp
    upscaled = cv2.resize(enhanced, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return upscaled

def group_into_rows(detections, lang):
    """
    Groups detections on the same horizontal band and sorts them LTR ('fr') or RTL ('ar').
    """
    if not detections:
        return []

    heights = [d["height"] for d in detections]
    row_tol = max(12.0, float(np.median(heights)) * 0.6)

    detections = sorted(detections, key=lambda d: d["y_center"])
    rows = []
    for d in detections:
        placed = False
        for row in rows:
            row_y = float(np.mean([item["y_center"] for item in row]))
            if abs(d["y_center"] - row_y) <= row_tol:
                row.append(d)
                placed = True
                break
        if not placed:
            rows.append([d])

    for row in rows:
        if lang == "ar":
            row.sort(key=lambda d: d["x_max"], reverse=True)  # Right -> Left
        else:
            row.sort(key=lambda d: d["x_min"])                 # Left -> Right

    return rows


def normalize_ar(text):
    """Normalize Arabic variants and strip diacritics/tatweel for matching."""
    t = re.sub(r"[\u064B-\u065F\u0640]", "", text)
    t = re.sub(r"[أإآ]", "ا", t)
    t = t.replace("ى", "ي")
    return t


def matches_anchor(text, keys, lang):
    """Matches field label keywords with fuzzy fallback for Arabic dot errors."""
    if lang == "fr":
        low = text.lower()
        return any(k in low for k in keys)

    norm_text = normalize_ar(text).replace(":", "").strip()
    norm_keys = [normalize_ar(k) for k in keys]
    if any(k in norm_text for k in norm_keys):
        return True

    words = norm_text.split()
    for k in norm_keys:
        for w in words:
            if len(w) >= 3 and SequenceMatcher(None, w, k).ratio() >= 0.75:
                return True
    return False


def boxes_overlap_x(a, b):
    """Returns True if two bounding boxes overlap horizontally."""
    return min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"]) > -4


def join_segment_texts(items, lang):
    """Joins adjacent row items, cleaning duplicate boundary letters on overlapping Arabic boxes."""
    cleaned = [it for it in items if it["text"].strip()]
    if not cleaned:
        return ""
    if lang != "ar":
        return " ".join(it["text"].strip() for it in cleaned)

    result = cleaned[0]["text"].strip()
    prev = cleaned[0]

    for curr in cleaned[1:]:
        curr_text = curr["text"].strip()
        if not curr_text:
            continue

        overlaps = boxes_overlap_x(prev, curr)
        prev_norm = normalize_ar(result)
        curr_norm = normalize_ar(curr_text)

        if overlaps and len(result) >= 2 and len(curr_text) >= 1:
            # Case 1: trailing isolated single letter duplicate, e.g. "شركة ا" + "الإسعاف"
            if len(result) >= 3 and result[-2] == " " and prev_norm[-1] == curr_norm[0]:
                result = result[:-2].rstrip()
            # Case 2: leading isolated single letter duplicate, e.g. "السريع" + "ع بالساحل"
            elif len(curr_text) >= 3 and curr_text[1] == " " and prev_norm[-1] == curr_norm[0]:
                curr_text = curr_text[2:].lstrip()
            # Case 3: duplicated boundary letter (e.g. "بورق" + "قيبة،" vs "السريع" + "عبالساحل")
            elif prev_norm[-1] == curr_norm[0]:
                tail = curr_text[1:]
                # If the remaining part starts with a common Arabic word prefix (e.g. "بال...", "ال..."), keep the space
                if tail.startswith(("بال", "ال", "لل", "وال", "فال")):
                    result = f"{result} {tail}"
                else:
                    result = result + tail
                prev = curr
                continue

        result = f"{result} {curr_text}"
        prev = curr

    return result


def extract_fields(detections, lang):
    """Extracts Company Name, Tax ID, and Address using 2D row pairing."""
    extracted = {
        "company_name": None,
        "tax_id": None,
        "address": None,
        "confidence_scores": {}
    }
    meta = {
        "address_label": None,
        "address_items": []
    }

    # Regex for Tunisian Matricule Fiscal (e.g., 1748920/A/M/000)
    tax_pattern = re.compile(r"\d{7}\s*/\s*[A-Z]\s*/\s*[A-Z]\s*/\s*\d{3}")
    rows = group_into_rows(detections, lang)

    if lang == "fr":
        company_keys = ["dénomination", "denomination", "sociale"]
        address_keys = ["adresse", "siège", "siege"]
    else:
        company_keys = ["الإسم", "الاسم", "الإجتماعي", "الاجتماعي"]
        address_keys = ["عنوان", "المقر"]

    for row in rows:
        for idx, item in enumerate(row):
            text = item["text"].strip()
            score = float(item["score"])

            # 1. Extract Tax ID anywhere on the row
            compact = text.replace(" ", "")
            tax_match = tax_pattern.search(compact)
            if tax_match:
                extracted["tax_id"] = tax_match.group(0).replace(" ", "")
                extracted["confidence_scores"]["tax_id"] = round(score, 4)

            # 2. Match Company Name anchor
            if extracted["company_name"] is None and matches_anchor(text, company_keys, lang):
                if ":" in text and len(text.split(":", 1)[1].strip()) > 3:
                    val, c = text.split(":", 1)[1].strip(), score
                elif idx + 1 < len(row):
                    rest = row[idx + 1:]
                    val = join_segment_texts(rest, lang)
                    c = float(np.mean([r["score"] for r in rest]))
                else:
                    continue
                extracted["company_name"] = val
                extracted["confidence_scores"]["company_name"] = round(c, 4)

            # 3. Match Address anchor
            if extracted["address"] is None and matches_anchor(text, address_keys, lang):
                if ":" in text and len(text.split(":", 1)[1].strip()) > 3:
                    val, c = text.split(":", 1)[1].strip(), score
                elif idx + 1 < len(row):
                    rest = row[idx + 1:]
                    val = join_segment_texts(rest, lang)
                    c = float(np.mean([r["score"] for r in rest]))
                    meta["address_label"] = item
                    meta["address_items"] = rest
                else:
                    continue
                extracted["address"] = val
                extracted["confidence_scores"]["address"] = round(c, 4)

    return extracted, meta


def split_line_into_words(line_img):
    """Splits a horizontal text-line crop into word x-ranges via vertical projection."""
    gray = cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    col_sum = (thresh > 0).sum(axis=0)

    # First collect non-empty x-runs
    runs = []
    in_word = False
    start = 0
    for x, val in enumerate(col_sum):
        if val > 0 and not in_word:
            start = x
            in_word = True
        elif val == 0 and in_word:
            if x - start >= 3:
                runs.append((start, x))
            in_word = False
    if in_word and len(col_sum) - start >= 3:
        runs.append((start, len(col_sum)))

    # Merge tiny intra-word gaps (e.g. disconnected Arabic letters within one word)
    h = line_img.shape[0]
    gap_thresh = max(8, int(h * 0.18))
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) < gap_thresh:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    return [seg for seg in merged if (seg[1] - seg[0]) >= 10]


def recover_ar_address_digits(processed_img, ar_addr_items, ar_label_item, fr_detections):
    """Recovers Western digits (e.g., 42, 4000) in an Arabic address row using per-word ocr_fr crops."""
    if not ar_addr_items or not ar_label_item or not fr_detections:
        return None

    img_h, img_w = processed_img.shape[:2]
    row_y = float(np.mean([it["y_center"] for it in ar_addr_items]))
    row_h = float(np.median([it["height"] for it in ar_addr_items]))
    row_tol = max(20.0, row_h * 0.8)

    # Find the matching French-detector line box on the same row to the left of the label
    line_candidates = [
        fd for fd in fr_detections
        if abs(fd["y_center"] - row_y) <= row_tol
        and fd["x_max"] <= ar_label_item["x_min"] + 15
    ]
    if not line_candidates:
        return None

    # Use the full horizontal span covering all candidates and Arabic value items
    lx_min = max(0, int(min([c["x_min"] for c in line_candidates] + [a["x_min"] for a in ar_addr_items]) - 12))
    lx_max = min(img_w, int(max([c["x_max"] for c in line_candidates] + [a["x_max"] for a in ar_addr_items]) + 12))
    ly_min = max(0, int(min([c["y_center"] - c["height"] / 2 for c in line_candidates]) - 10))
    ly_max = min(img_h, int(max([c["y_center"] + c["height"] / 2 for c in line_candidates]) + 10))

    line_crop = processed_img[ly_min:ly_max, lx_min:lx_max]
    if line_crop.size == 0:
        return None

    # Clean Arabic tokens (drop isolated Eastern-Arabic digits like "٥")
    tokens = []
    for it in ar_addr_items:
        txt_clean = re.sub(r"[\u0660-\u0669]+", "", it["text"]).strip()
        if not txt_clean:
            continue
        tokens.append({
            "text": txt_clean,
            "score": it["score"],
            "x_min": it["x_min"],
            "x_max": it["x_max"],
            "x_center": (it["x_min"] + it["x_max"]) / 2.0,
        })

    existing_digits = set(re.findall(r"\d+", " ".join(t["text"] for t in tokens)))

    # Segment the line into individual word crops and OCR each isolated crop with ocr_fr
    word_segs = split_line_into_words(line_crop)
    digit_tokens = []
    pad = 32
    for sx, ex in word_segs:
        word_x_min = lx_min + sx
        word_x_max = lx_min + ex
        word_x_center = (word_x_min + word_x_max) / 2.0

        wc = line_crop[:, sx:ex]
        padded = cv2.copyMakeBorder(wc, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(248, 246, 240))
        w_res = ocr_fr.predict(padded)
        w_dets = parse_ocr_results(w_res)
        for wd in w_dets:
            cand = re.sub(r"[^\d]", "", wd["text"].strip())
            if cand and len(cand) >= 2 and wd["score"] >= 0.70 and cand not in existing_digits:
                # Ensure the detected text is actually mostly digits (not Arabic junk with 1 stray digit)
                raw_no_space = wd["text"].replace(" ", "")
                if len(cand) / max(1, len(raw_no_space)) >= 0.8:
                    digit_tokens.append({
                        "text": cand,
                        "score": wd["score"],
                        "x_min": word_x_min,
                        "x_max": word_x_max,
                        "x_center": word_x_center,
                    })
                    existing_digits.add(cand)

    if not digit_tokens:
        return None

    combined = sorted(tokens + digit_tokens, key=lambda t: t["x_center"], reverse=True)
    return join_segment_texts(combined, "ar")

def evaluate_accuracy(predicted, truth):
    """Calculates character-level similarity accuracy against ground truth."""
    scores = {}
    for key in ["company_name", "tax_id", "address"]:
        pred_val = str(predicted.get(key) or "")
        true_val = str(truth.get(key) or "")
        similarity = SequenceMatcher(None, pred_val, true_val).ratio() * 100
        scores[key] = round(similarity, 2)
    scores["overall_accuracy_pct"] = round(sum(scores.values()) / 3, 2)
    return scores

def parse_ocr_results(results):
    detections = []
    if results and len(results) > 0:
        res = results[0]
        polys = res.get("dt_polys", [])
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])

        for poly, text, score in zip(polys, texts, scores):
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            detections.append({
                "text": text,
                "score": float(score),
                "x_min": min(xs),
                "x_max": max(xs),
                "y_center": (min(ys) + max(ys)) / 2.0,
                "height": max(1.0, max(ys) - min(ys)),
            })
    return detections

def run_demo():
    files = [("doc_french.jpg", "fr"), ("doc_arabic.jpg", "ar")]
    final_output = []

    for filename, lang in files:
        processed_img = preprocess_image(filename)
        ocr_engine = ocr_fr if lang == "fr" else ocr_ar

        results = ocr_engine.predict(processed_img)
        detections = parse_ocr_results(results)
        extracted_data, meta = extract_fields(detections, lang)

        # Fallback: reuse French/Latin OCR once on Arabic docs for Tax ID and address digits
        if lang == "ar":
            need_tax = extracted_data["tax_id"] is None
            need_addr_digits = (
                extracted_data["address"] is not None
                and len(re.findall(r"[0-9]+", extracted_data["address"])) < 2
            )
            if need_tax or need_addr_digits:
                fr_results = ocr_fr.predict(processed_img)
                fr_detections = parse_ocr_results(fr_results)

                if need_tax:
                    fr_extracted, _ = extract_fields(fr_detections, "fr")
                    if fr_extracted["tax_id"]:
                        extracted_data["tax_id"] = fr_extracted["tax_id"]
                        extracted_data["confidence_scores"]["tax_id"] = fr_extracted["confidence_scores"]["tax_id"]

                if need_addr_digits:
                    recovered_addr = recover_ar_address_digits(
                        processed_img,
                        meta["address_items"],
                        meta["address_label"],
                        fr_detections
                    )
                    if recovered_addr:
                        extracted_data["address"] = recovered_addr

        accuracy_report = evaluate_accuracy(extracted_data, GROUND_TRUTH[filename])

        rows = group_into_rows(detections, lang)
        raw_lines = [" | ".join(item["text"] for item in row) for row in rows]

        final_output.append({
            "document": filename,
            "language": lang,
            "raw_ocr_lines": raw_lines,
            "extracted_data": extracted_data,
            "accuracy_evaluation": accuracy_report
        })

    print(json.dumps(final_output, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    run_demo()