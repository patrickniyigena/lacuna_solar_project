import cv2
import easyocr
import re
from pathlib import Path
import pytesseract

# Initialize the EasyOCR reader globally so it doesn't reload the AI model on every function call.
# gpu=True ensures it uses your RTX 2050 for blazing fast text recognition.
reader = easyocr.Reader(['en'], gpu=True)

def extract_gps_from_image(image_path, show_crop=False):
    """
    Reads an image, crops the top-left corner, and extracts GPS coordinates via OCR.
    Returns (latitude, longitude) as floats, or (None, None) if not found.
    """
    # 1. Load the image using OpenCV
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error loading image: {image_path}")
        return None, None

    # 2. Crop the top-left corner to isolate the timestamp/GPS text
    # The drone images in this dataset stamp the coordinates in the top 150x500 pixels
    # Change crop_h from 150 to 250 to capture the second line of text
    crop_h, crop_w = 250, 1000 
    cropped_img = img[0:crop_h, 0:crop_w]
    
    if show_crop:
        import matplotlib.pyplot as plt
        plt.imshow(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
        plt.title("Cropped Region for OCR")
        plt.show()

    # 3. Perform OCR on the cropped region
    # detail=0 returns just a list of the text strings found instead of complex bounding boxes
    # 3. Perform OCR on the cropped region
    ocr_results = reader.readtext(cropped_img, detail=0)
    extracted_text = " ".join(ocr_results)
    
    # Let's peek into the AI's brain to see what it actually read
    print(f"DEBUG - Raw OCR Text: {extracted_text}")

    # 4. Use a highly forgiving Regex
    # This just looks for a decimal number, ignores whatever junk is next (.*?)\, 
    # finds N or S, ignores junk, finds another decimal, ignores junk, finds E or W.
    # 4. Tighter Regex: Forces the number and the N/S/E/W to be directly next to each other
    # 5. Proximity Regex: Allows up to 4 characters of "OCR garbage" (like o, O, 0, *, ') 
    # between the number and the directional letter.
    gps_pattern = r"(\d+[\.,]\d+).{0,4}?([NS]).{0,5}?(\d+[\.,]\d+).{0,4}?([EW])"
    match = re.search(gps_pattern, extracted_text, re.IGNORECASE)

    if match:
        lat_val, lat_dir, lon_val, lon_dir = match.groups()

        # Clean up the OCR typos by forcing commas back to dots
        lat_val = lat_val.replace(',', '.')
        lon_val = lon_val.replace(',', '.')

        # Convert to float
        latitude = float(lat_val) * (-1 if lat_dir.upper() == 'S' else 1)
        longitude = float(lon_val) * (-1 if lon_dir.upper() == 'W' else 1)
        
        return latitude, longitude
    else:
        # Returns None if no GPS data is found (e.g., on the satellite-origin images)
        return None, None

if __name__ == "__main__":
    # --- Quick Test ---
    # This block only runs if you execute this file directly.
    BASE_DIR = Path(__file__).resolve().parent.parent
    test_img = BASE_DIR / "data" / "images" / "ID20ind5kyWq.jpg"
    
    if test_img.exists():
        print(f"Testing OCR extraction on {test_img.name}...")
        lat, lon = extract_gps_from_image(test_img, show_crop=True)
        print(f"Extracted -> Latitude: {lat}, Longitude: {lon}")
    else:
        print("Test image not found.")