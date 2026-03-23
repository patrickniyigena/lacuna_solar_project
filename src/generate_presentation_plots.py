import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None

# --- 1. Set Academic & Professional Styling ---
# This ensures the fonts are large enough for a projector screen
if sns is not None:
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_context("talk", font_scale=1.1)
else:
    plt.style.use('ggplot')
    plt.rcParams.update({
        "axes.titlesize": 18,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })
colors = ["#2ecc71", "#e74c3c", "#3498db"] # Green, Red, Blue

# Create an output folder for the presentation images
os.makedirs("presentation_assets", exist_ok=True)
BASE_DIR = Path(__file__).resolve().parent.parent
LATENCY_CSV = BASE_DIR / "temp" / "latency_metrics.csv"

print("Generating high-resolution plots for slide deck...")

stage_columns = [
    "file_write_s",
    "gps_ocr_s",
    "preprocess_s",
    "inference_s",
    "postprocess_s",
    "encode_s",
    "total_s"
]

if LATENCY_CSV.exists() and LATENCY_CSV.stat().st_size > 0:
    latency_df = pd.read_csv(LATENCY_CSV)
    latency_df = latency_df.dropna(subset=["total_s"])
else:
    # Fallback values modeled on the current API pipeline:
    # file write + OCR + preprocessing + inference + annotation + JPEG/base64 encoding.
    np.random.seed(42)
    batch_size = 150
    latency_df = pd.DataFrame({
        "file_write_s": np.random.normal(loc=0.05, scale=0.01, size=batch_size),
        "gps_ocr_s": np.random.normal(loc=0.90, scale=0.12, size=batch_size),
        "preprocess_s": np.random.normal(loc=0.08, scale=0.02, size=batch_size),
        "inference_s": np.random.normal(loc=2.10, scale=0.30, size=batch_size),
        "postprocess_s": np.random.normal(loc=0.18, scale=0.05, size=batch_size),
        "encode_s": np.random.normal(loc=0.14, scale=0.04, size=batch_size),
    })
    for col in latency_df.columns:
        latency_df[col] = np.clip(latency_df[col], 0.01, None)
    latency_df["total_s"] = latency_df[
        ["file_write_s", "gps_ocr_s", "preprocess_s", "inference_s", "postprocess_s", "encode_s"]
    ].sum(axis=1)

latency_source = "real latency log" if LATENCY_CSV.exists() and LATENCY_CSV.stat().st_size > 0 else "implementation-aware fallback estimate"
total_latency = latency_df["total_s"]
avg_stage_latency = latency_df[stage_columns[:-1]].mean().sort_values(ascending=False)

# --- PLOT 1: End-to-End Latency Distribution ---
plt.figure(figsize=(10, 6))
if sns is not None:
    sns.histplot(total_latency, bins=20, kde=True, color=colors[2], edgecolor="black")
else:
    plt.hist(total_latency, bins=20, color=colors[2], edgecolor="black", alpha=0.85)

plt.axvline(total_latency.mean(), color='red', linestyle='dashed', linewidth=2, 
            label=f'Avg End-to-End Latency: {total_latency.mean():.2f}s')

plt.title('Faster R-CNN End-to-End Latency', pad=20, fontweight='bold')
plt.xlabel('Processing Time per Image (Seconds)')
plt.ylabel('Frequency (Number of Images)')
plt.figtext(0.5, -0.02, f"Source: {latency_source}", ha='center', fontsize=11)
plt.legend()
plt.tight_layout()

plt.savefig('presentation_assets/slide_latency_plot.png', dpi=300, transparent=False)
plt.close()
print("Saved: presentation_assets/slide_latency_plot.png")

# --- PLOT 2: Stage-by-Stage Latency Breakdown ---
plt.figure(figsize=(11, 6))
stage_labels = avg_stage_latency.index.str.replace("_s", "").str.replace("_", " ").str.title()
stage_palette = ["#34495e", "#16a085", "#2980b9", "#8e44ad", "#d35400", "#7f8c8d"]
if sns is not None:
    ax = sns.barplot(
        x=stage_labels,
        hue=stage_labels,
        y=avg_stage_latency.values,
        palette=stage_palette,
        legend=False
    )
else:
    ax = plt.gca()
    ax.bar(stage_labels, avg_stage_latency.values, color=stage_palette[:len(stage_labels)], edgecolor="black")

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.2f}s",
        (p.get_x() + p.get_width() / 2., p.get_height()),
        ha='center',
        va='bottom',
        xytext=(0, 8),
        textcoords='offset points',
        fontweight='bold'
    )

plt.title('Average Latency Breakdown by Pipeline Stage', pad=20, fontweight='bold')
plt.xlabel('')
plt.ylabel('Average Time (Seconds)')
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig('presentation_assets/slide_latency_breakdown_plot.png', dpi=300, transparent=False)
plt.close()
print("Saved: presentation_assets/slide_latency_breakdown_plot.png")


# --- PLOT 3: Asset Class Imbalance (The "Why we need AI" slide) ---
# Simulating the exact retention/densification math from your dataset
data = {'Asset Type': ['Solar Panels', 'Solar Boilers', 'Empty/Noise Tiles'],
        'Count': [3523, 842, 2681]}
df_assets = pd.DataFrame(data)

plt.figure(figsize=(10, 6))
if sns is not None:
    ax = sns.barplot(
        x='Asset Type',
        hue='Asset Type',
        y='Count',
        data=df_assets,
        palette=[colors[0], colors[1], '#95a5a6'],
        legend=False
    )
else:
    ax = plt.gca()
    ax.bar(df_assets['Asset Type'], df_assets['Count'], color=[colors[0], colors[1], '#95a5a6'], edgecolor="black")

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
print("Saved: presentation_assets/slide_distribution_plot.png")

plot_suggestions = """Suggested computer vision plots for the presentation:
1. Precision-recall curve per class to show detector quality beyond a single mAP value.
2. Confusion matrix at the object/class level to highlight panel-vs-boiler failure modes.
3. Detections-per-image histogram to show scene complexity across the dataset.
4. Confidence score distribution split by class to justify the deployed confidence threshold.
5. Latency vs. detection count scatter plot to show whether crowded scenes slow post-processing.
6. Example qualitative panel with true positives, false positives, and missed detections.
"""

with open("presentation_assets/plot_recommendations.txt", "w", encoding="utf-8") as f:
    f.write(plot_suggestions)

print("Saved: presentation_assets/plot_recommendations.txt")

print("All presentation assets generated successfully!")
