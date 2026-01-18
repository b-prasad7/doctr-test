import datetime
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Any

import numpy as np
import cv2
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from pdf2image import convert_from_path
from tabulate import tabulate


# -----------------------------
# Configuration
# -----------------------------
PDF_PATH = "./account-statements.pdf"  
OUTPUT_DIR = "pdf_pages"  # Directory to save PNG images
DPI = 200  # DPI for PDF to PNG conversion (lower = faster, higher = better quality)
Y_THRESHOLD = 15  # Threshold for clustering rows
MAX_WORKERS = 4  # Number of parallel workers for page processing


def convert_pdf_to_pngs(pdf_path: str, output_dir: str, dpi: int = 200) -> List[str]:
    """
    Convert PDF to PNG images.
    Returns list of PNG file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Converting PDF to PNG images (DPI={dpi})...")
    t_start = datetime.datetime.now()
    
    # Convert PDF to images
    images = convert_from_path(
        pdf_path,
        dpi=dpi,
        fmt='png',
        thread_count=MAX_WORKERS,  # Parallel conversion
        use_pdftocairo=True  # Faster rendering
    )
    
    png_paths = []
    for i, image in enumerate(images):
        png_path = os.path.join(output_dir, f"page_{i + 1}.png")
        image.save(png_path, "PNG", optimize=True)
        png_paths.append(png_path)
    
    t_end = datetime.datetime.now()
    print(f"Converted {len(png_paths)} pages in {t_end - t_start}")
    
    return png_paths


def cluster_rows(words: List[Dict], y_threshold: int = 15) -> List[List[Dict]]:
    """
    Cluster words into rows based on Y coordinate proximity.
    """
    if not words:
        return []
    
    # Sort by top coordinate
    words_sorted = sorted(words, key=lambda x: x["abs_box"][1])
    rows = []
    current_row = [words_sorted[0]]

    for wobj in words_sorted[1:]:
        prev_y = current_row[-1]["abs_box"][1]
        curr_y = wobj["abs_box"][1]

        if abs(curr_y - prev_y) < y_threshold:
            current_row.append(wobj)
        else:
            rows.append(current_row)
            current_row = [wobj]

    rows.append(current_row)
    return rows


def extract_words_from_page(page_data: Dict, img_width: int, img_height: int) -> List[Dict]:
    """
    Extract words with absolute coordinates from a page.
    """
    words = []
    
    for block in page_data["blocks"]:
        for line in block["lines"]:
            for word in line["words"]:
                (x0, y0), (x1, y1) = word["geometry"]
                words.append({
                    "text": word["value"],
                    "box": word["geometry"],
                    "abs_box": [
                        int(x0 * img_width), int(y0 * img_height),
                        int(x1 * img_width), int(y1 * img_height)
                    ]
                })
    
    return words


def process_page_result(page_data: Dict, page_num: int, png_path: str) -> Dict[str, Any]:
    """
    Process OCR result for a single page and extract table data.
    """
    # Get image dimensions
    img = cv2.imread(png_path)
    h, w = img.shape[:2]
    
    # Extract words
    words = extract_words_from_page(page_data, w, h)
    
    if not words:
        return {"page_num": page_num, "table": [], "word_count": 0}
    
    # Cluster into rows
    rows = cluster_rows(words, Y_THRESHOLD)
    
    # Sort each row left to right and extract text
    table = []
    for row in rows:
        row_sorted = sorted(row, key=lambda x: x["abs_box"][0])
        table.append([w["text"] for w in row_sorted])
    
    return {
        "page_num": page_num,
        "table": table,
        "word_count": len(words)
    }


def process_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Main function to process PDF and extract tables from all pages.
    """
    t_total_start = datetime.datetime.now()
    
    # -----------------------------
    # 1. Convert PDF to PNGs
    # -----------------------------
    png_paths = convert_pdf_to_pngs(pdf_path, OUTPUT_DIR, DPI)
    
    if not png_paths:
        print("No pages found in PDF!")
        return []
    
    # -----------------------------
    # 2. Load DocTR OCR model (once)
    # -----------------------------
    print("Loading OCR model...")
    t_model_start = datetime.datetime.now()
    model = ocr_predictor(pretrained=True)
    t_model_end = datetime.datetime.now()
    print(f"Model loaded in {t_model_end - t_model_start}")
    
    # -----------------------------
    # 3. Load all images as document (batch processing)
    # -----------------------------
    print(f"Running OCR on {len(png_paths)} pages...")
    t_ocr_start = datetime.datetime.now()
    
    # DocTR can process multiple images at once for efficiency
    doc = DocumentFile.from_images(png_paths)
    result = model(doc)
    
    t_ocr_end = datetime.datetime.now()
    print(f"OCR completed in {t_ocr_end - t_ocr_start}")
    
    # -----------------------------
    # 4. Process all pages and extract tables
    # -----------------------------
    print("Extracting tables from pages...")
    t_extract_start = datetime.datetime.now()
    
    all_pages_data = result.export()["pages"]
    page_results = []
    
    # Process pages in parallel
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for i, (page_data, png_path) in enumerate(zip(all_pages_data, png_paths)):
            future = executor.submit(process_page_result, page_data, i + 1, png_path)
            futures[future] = i + 1
        
        for future in as_completed(futures):
            page_result = future.result()
            page_results.append(page_result)
    
    # Sort by page number
    page_results.sort(key=lambda x: x["page_num"])
    
    t_extract_end = datetime.datetime.now()
    print(f"Table extraction completed in {t_extract_end - t_extract_start}")
    
    t_total_end = datetime.datetime.now()
    print(f"\n{'='*60}")
    print(f"Total processing time: {t_total_end - t_total_start}")
    print(f"{'='*60}\n")
    
    return page_results


def print_all_tables(page_results: List[Dict[str, Any]]) -> None:
    """
    Print tables from all pages in a formatted way.
    """
    for result in page_results:
        table = result["table"]
        if table:
            for row in table:
                # print the first column and last column only
                if len(row) >= 2:
                    print(f"{row[0]:<30} ... {row[-1]:>30}")


if __name__ == "__main__":
    # Check if PDF path is provided as argument
    if len(sys.argv) > 1:
        PDF_PATH = sys.argv[1]
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found: {PDF_PATH}")
        print("Usage: python test_doctr.py <path_to_pdf>")
        sys.exit(1)
    
    print(f"Processing PDF: {PDF_PATH}")
    print(f"{'='*60}\n")
    
    # Process PDF
    page_results = process_pdf(PDF_PATH)
    
    # Print all tables
    print_all_tables(page_results)
    
