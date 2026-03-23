import pandas as pd
import os
import shutil

# --- Configuration ---
CSV_PATH = "frontend/solar_database.csv"  # Path to your master CSV
DEMO_DIR = "demo_images"                  # Where the 30 images will be saved

SOURCE_IMAGE_DIR = "data/images" 

os.makedirs(DEMO_DIR, exist_ok=True)

print("🔍 Searching database for confirmed solar assets with GPS...")

# 1. Load the database
df = pd.read_csv(CSV_PATH)

# 2. Filter 1: Must have GPS coordinates
df_clean = df.dropna(subset=['Latitude', 'Longitude'])

# 3. Filter 2: Must have at least one panel OR boiler
df_positive = df_clean[(df_clean['Solar_Panels'] > 0) | (df_clean['Solar_Boilers'] > 0)]

print(f"✅ Found {len(df_positive)} perfectly valid images in the database.")

# 4. Select exactly 30 images (Randomized so it's a good mix)
if len(df_positive) >= 30:
    demo_df = df_positive.sample(n=30, random_state=42) # random_state ensures you get the same 30 every time
else:
    print(f"⚠️ Only found {len(df_positive)} valid images, copying all of them.")
    demo_df = df_positive

# 5. Copy the physical files into the new demo folder
success_count = 0
for filename in demo_df['Filename']:
    src_path = os.path.join(SOURCE_IMAGE_DIR, filename)
    dst_path = os.path.join(DEMO_DIR, filename)
    
    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
        success_count += 1
    else:
        print(f"❌ Could not find image on hard drive: {filename}")

print(f"🎉 Successfully packaged {success_count} images into the '{DEMO_DIR}' folder!")
print("Ready for CMU Africa presentation.")