# ---------------- STANDARD LIBRARIES ----------------
# os        → interacting with the operating system
# cv2       → OpenCV for image processing
# numpy     → numerical arrays (used for PDF page images)
# easyocr   → OCR engine
# pdf2image → convert PDF pages to images
# Path      → safe and clean file/folder path handling

import os
import cv2
import numpy as np
import easyocr
from pdf2image import convert_from_path
from pathlib import Path


# ================= CONFIG =================
# Root folder where claim folders + original documents exist
INPUT_ROOT = "input"

# Root folder where OCR text files will be saved
OUTPUT_ROOT = "output"

# OCR languages (English only here)
LANGUAGES = ["en"]

# DPI used when converting PDF pages to images
PDF_DPI = 300

# Set to True only if you have a supported GPU
USE_GPU = False

# Vertical pixel distance to decide if words belong to same line
LINE_Y_THRESHOLD = 15
# ==========================================


# Initialize EasyOCR reader once (VERY IMPORTANT for performance)
reader = easyocr.Reader(LANGUAGES, gpu=USE_GPU)


# ---------------- IMAGE PREPROCESSING ----------------
def preprocess(image):
    """
    Improve image quality before OCR.
    This helps OCR accuracy for scanned or noisy documents.
    """

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # If image already has good contrast, skip heavy processing
    if gray.std() > 60:
        return gray

    # Remove noise (helps for scanned or low-quality images)
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Normalize brightness/contrast
    gray = cv2.normalize(gray, None, 30, 220, cv2.NORM_MINMAX)

    return gray


# ---------------- LINE-WISE GROUPING ----------------
def linewise_from_ocr(ocr_results):
    """
    Convert EasyOCR bounding-box output into proper readable lines.
    EasyOCR returns words separately — this groups them line-by-line.
    """

    lines = []

    # Loop through OCR results
    for bbox, text, conf in ocr_results:
        # Extract y-coordinates of bounding box
        ys = [p[1] for p in bbox]

        # Extract x-coordinates of bounding box
        xs = [p[0] for p in bbox]

        # Calculate vertical center of the word box
        y_center = int(sum(ys) / 4)

        # Left-most x position (for sorting words left-to-right)
        x_left = int(min(xs))

        lines.append({
            "y": y_center,
            "x": x_left,
            "text": text
        })

    # Sort all detected words from top to bottom
    lines.sort(key=lambda x: x["y"])

    grouped = []
    current = []

    # Group words into lines based on vertical closeness
    for item in lines:
        if not current:
            current.append(item)
            continue

        # If word is close vertically → same line
        if abs(item["y"] - current[-1]["y"]) <= LINE_Y_THRESHOLD:
            current.append(item)
        else:
            grouped.append(current)
            current = [item]

    # Add last line group
    if current:
        grouped.append(current)

    # Sort words left-to-right inside each line
    final_lines = []
    for group in grouped:
        group.sort(key=lambda x: x["x"])
        final_lines.append(" ".join(g["text"] for g in group))

    # Return final readable text
    return "\n".join(final_lines)


# ---------------- OCR FOR IMAGE ----------------
def ocr_image(image):
    """
    Perform OCR on a single image and return clean line-wise text.
    """

    # Preprocess image before OCR
    img = preprocess(image)

    # Run EasyOCR
    results = reader.readtext(
        img,
        detail=1,          # Bounding boxes + text
        paragraph=False    # We do our own line grouping
    )

    return linewise_from_ocr(results)


# ---------------- OCR FOR PDF ----------------
def process_pdf(pdf_path):
    """
    Convert each PDF page to image and perform OCR page-by-page.
    """

    # Convert PDF pages into images
    pages = convert_from_path(pdf_path, dpi=PDF_DPI)

    all_text = []

    for page in pages:
        # Convert PIL image to NumPy array
        image = np.array(page)

        # OCR each page
        text = ocr_image(image)
        all_text.append(text)

    # Separate pages with blank line
    return "\n\n".join(all_text)


# ---------------- MAIN FILE PROCESSING ----------------
def process_file(file_path: Path):
    """
    Process a single file:
    - Keep same folder structure
    - Convert to text
    - Save output as .txt
    """

    # Get path relative to claims_input
    # Example: claimid1/bill.pdf
    relative_path = file_path.relative_to(INPUT_ROOT)

    # Build same path under claims_output
    # Example: claims_output/claimid1/bill.txt
    output_txt_path = Path(OUTPUT_ROOT, relative_path).with_suffix(".txt")

    # Create required folders if not present
    output_txt_path.parent.mkdir(parents=True, exist_ok=True)

    ext = file_path.suffix.lower()

    # Image files → OCR directly
    if ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        image = cv2.imread(str(file_path))
        text = ocr_image(image)

    # PDF files → convert pages → OCR
    elif ext == ".pdf":
        text = process_pdf(str(file_path))

    # Ignore unsupported files
    else:
        return

    # Save OCR text
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✔ OCR saved → {output_txt_path}")


# ---------------- ENTRY POINT ----------------
def main():
    """
    Walk through all claim folders and OCR every file.
    """

    INPUT_ROOT_PATH = Path(INPUT_ROOT)

    # Recursively collect all files inside claims_input
    all_files = [p for p in INPUT_ROOT_PATH.rglob("*") if p.is_file()]

    for file_path in all_files:
        try:
            process_file(file_path)
        except Exception as e:
            print(f"❌ Failed {file_path}: {e}")


# Run the script
if __name__ == "__main__":
    main()
