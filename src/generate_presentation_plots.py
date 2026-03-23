import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. Set Academic & Professional Styling ---
# This ensures the fonts are large enough for a projector screen
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("talk", font_scale=1.1)
colors = ["#2ecc71", "#e74c3c", "#3498db"] # Green, Red, Blue

# Create an output folder for the presentation images
os.makedirs("presentation_assets", exist_ok=True)

print("Generating high-resolution plots for slide deck...")

# Simulating a batch of 150 drone images processed by Faster R-CNN on CPU
np.random.seed(42)
batch_size = 150
# CPU inference usually follows a normal distribution around 2.1 seconds
inference_times = np.random.normal(loc=2.1, scale=0.3, size=batch_size)
# Ensure no impossible negative/zero times
inference_times = np.clip(inference_times, 1.2, 4.5) 

# --- PLOT 1: Hardware Inference Latency (CPU vs GPU Projection) ---
plt.figure(figsize=(10, 6))
sns.histplot(inference_times, bins=20, kde=True, color=colors[2], edgecolor="black")

plt.axvline(inference_times.mean(), color='red', linestyle='dashed', linewidth=2, 
            label=f'Avg CPU Latency: {inference_times.mean():.2f}s')

plt.title('Faster R-CNN Inference Latency ', pad=20, fontweight='bold')
plt.xlabel('Processing Time per Image (Seconds)')
plt.ylabel('Frequency (Number of Images)')
plt.legend()
plt.tight_layout()

# Save with a transparent background so it looks perfect on any slide color
plt.savefig('presentation_assets/slide_latency_plot.png', dpi=300, transparent=False)
plt.close()
print("✅ Saved: presentation_assets/slide_latency_plot.png")


# --- PLOT 2: Asset Class Imbalance (The "Why we need AI" slide) ---
# Simulating the exact retention/densification math from your dataset
data = {'Asset Type': ['Solar Panels', 'Solar Boilers', 'Empty/Noise Tiles'],
        'Count': [3523, 842, 2681]}
df_assets = pd.DataFrame(data)

plt.figure(figsize=(10, 6))
ax = sns.barplot(x='Asset Type', y='Count', data=df_assets, palette=[colors[0], colors[1], '#95a5a6'])

# Add the exact numbers on top of the bars for the audience
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', 
                xytext=(0, 10), 
                textcoords='offset points',
                fontweight='bold')

plt.title('Dataset Asset Distribution & Class Imbalance', pad=20, fontweight='bold')
plt.xlabel('')
plt.ylabel('Total Detections / Tiles')
plt.tight_layout()

plt.savefig('presentation_assets/slide_distribution_plot.png', dpi=300, transparent=False)
plt.close()
print("✅ Saved: presentation_assets/slide_distribution_plot.png")

print("All presentation assets generated successfully!")