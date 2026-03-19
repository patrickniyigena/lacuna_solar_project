import os
import shutil
import pandas as pd

def extract_gps_images():
    csv_file = os.path.join('data', 'solar_database.csv')
    source_dir = os.path.join('data', 'images')
    output_dir = os.path.join('data', 'test_image')
    num_images = 20

    # 1. Verify source paths
    if not os.path.exists(csv_file):
        print(f"Error: Could not find '{csv_file}'.")
        return
    if not os.path.exists(source_dir):
        print(f"Error: Could not find the source directory '{source_dir}'.")
        return

    df = pd.read_csv(csv_file)

    # 2. Automatically detect columns for Coordinates and ID
    lat_col = next((c for c in df.columns if 'lat' in c.lower() or 'y' in c.lower()), None)
    lon_col = next((c for c in df.columns if 'lon' in c.lower() or 'x' in c.lower()), None)
    id_col = next((c for c in df.columns if 'id' in c.lower() or 'name' in c.lower() or 'file' in c.lower()), None)

    if not (lat_col and lon_col and id_col):
        print("Error: Could not automatically detect latitude, longitude, or ID columns.")
        print(f"Available columns: {df.columns.tolist()}")
        return

    print(f"Using columns -> ID: '{id_col}', Lat: '{lat_col}', Lon: '{lon_col}'")

    # 3. Filter for confirmed GPS coordinates and select 20
    df_with_gps = df.dropna(subset=[lat_col, lon_col])
    selected_images = df_with_gps.head(num_images)

    if selected_images.empty:
        print("No images with confirmed GPS coordinates found in the CSV.")
        return

    # 4. Prepare output directory
    os.makedirs(output_dir, exist_ok=True)

    # 5. Find and copy the images
    copied_count = 0
    available_files = os.listdir(source_dir)

    for _, row in selected_images.iterrows():
        image_id = str(row[id_col])
        
        # Find the matching file in the directory (handles missing extensions in CSV)
        matching_files = [f for f in available_files if f.startswith(image_id)]
        
        if matching_files:
            # Take the first match if multiple exist (e.g., img.jpg, img.xml)
            filename = matching_files[0] 
            source_path = os.path.join(source_dir, filename)
            dest_path = os.path.join(output_dir, filename)
            
            shutil.copy2(source_path, dest_path)
            print(f"Copied: {filename}")
            copied_count += 1
        else:
            print(f"Warning: Could not find an image matching ID '{image_id}' in {source_dir}")

    print(f"\n✅ Success! Copied {copied_count} images to '{output_dir}'.")

if __name__ == "__main__":
    extract_gps_images()