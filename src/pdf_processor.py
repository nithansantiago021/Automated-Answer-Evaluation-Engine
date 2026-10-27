import os
from typing import List, Union

import pymupdf
from PIL import Image


def pdf_to_images(pdf_path: str, dpi: int = 300) -> List[Image.Image]:
    """
    Convert PDF pages to PIL images at specified DPI.
    
    Args:
        pdf_path: Path to the PDF file
        dpi: Resolution in dots per inch (default 300)
        
    Returns:
        List of PIL Image objects, one per page
    """
    images = []
    doc = pymupdf.open(pdf_path)
    try:
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        for page_num in range(len(doc)):
            page = doc[page_num]
            pix = page.get_pixmap(matrix=matrix)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        return images
    finally:
        doc.close()


def load_image(image_path: str) -> List[Image.Image]:
    """
    Load an image file directly as a PIL image.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        List containing a single PIL Image object
    """
    img = Image.open(image_path)
    # Convert to RGB if necessary
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return [img]


def process_file(file_path: str, dpi: int = 300) -> List[Image.Image]:
    """
    Process a file (PDF or image) and convert to PIL images.
    PDF pages are converted at 300 DPI by default.
    Image files are loaded directly.
    
    Args:
        file_path: Path to PDF or image file
        dpi: Resolution for PDF conversion (default 300)
        
    Returns:
        List of PIL Image objects
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    file_ext = os.path.splitext(file_path)[1].lower()
    
    # Check if it's a PDF
    if file_ext == '.pdf':
        return pdf_to_images(file_path, dpi=dpi)
    
    # Check if it's an image
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.webp']
    if file_ext in image_extensions:
        return load_image(file_path)
    
    # Try to open as PDF first, if fails try as image
    try:
        return pdf_to_images(file_path, dpi=dpi)
    except Exception:
        try:
            return load_image(file_path)
        except Exception as e:
            raise ValueError(f"Unsupported file format or corrupted file: {file_path}") from e


# Alias for flexibility
def process_pdf_or_image(file_path: str, dpi: int = 300) -> List[Image.Image]:
    return process_file(file_path, dpi=dpi)


# Make it compatible with different naming conventions
convert_pdf_to_images = pdf_to_images
load_pdf_or_image = process_file
