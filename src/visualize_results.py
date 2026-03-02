import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

def generate_comparative_chart():
    # Set the style for an academic/professional look
    sns.set_theme(style="whitegrid")
    
    # The Data
    models = ['YOLOv8 Baseline\n(Single-Stage / CSPDarknet)', 'Faster R-CNN\n(Two-Stage / ResNet-50)']
    map50_scores = [52.7, 74.3]  # Your actual training results!
    
    plt.figure(figsize=(10, 6))
    
    # Create the bar chart
    bars = sns.barplot(x=models, y=map50_scores, palette=['#ff9999', '#66b3ff'])
    
    # Add the percentage labels on top of the bars
    for bar in bars.patches:
        bars.annotate(format(bar.get_height(), '.1f') + '%', 
                      (bar.get_x() + bar.get_width() / 2., bar.get_height()), 
                      ha = 'center', va = 'center', 
                      size=14, weight='bold', xytext=(0, 8), 
                      textcoords='offset points')

    # Formatting the chart
    plt.title('AI Architecture Comparison: Solar Asset Detection', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('mAP@50 Accuracy (%)', fontsize=14, fontweight='bold')
    plt.ylim(0, 100)
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=12)
    
    # Add a subtle horizontal line at the 70% threshold goal
    plt.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Project Goal (70%)')
    plt.legend()

    # Save the output
    output_path = REPORT_DIR / 'model_comparison_chart.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Success! Chart saved to: {output_path}")
    
    # Show the plot live
    plt.show()

if __name__ == "__main__":
    generate_comparative_chart()