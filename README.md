# Bridging the Energy Gap: Solar Asset Detection in Madagascar

This repository contains the codebase for our computer vision system designed to detect, classify, and count solar photovoltaic (PV) panels and solar boilers from high-resolution satellite and drone imagery.

This project aims to inform sustainable energy distribution and national energy policy in Madagascar by generating a geo-spatial database and heatmaps of solar energy adoption.

## Project Structure

* `src/`: Contains core machine learning modules (preprocessing, object detection using YOLO, OCR for GPS extraction).
* `api/`: Contains the deployment code (FastAPI).

## Setup Instructions for Teammates

### 1. Environment Setup
Clone this repository to your local machine:
```bash
git clone <YOUR-GITHUB-REPO-URL-HERE>
cd lacuna_solar_project
pip install -r requirements.txt


### Step 3: Initialize Git and Push to GitHub
Now that your `.gitignore` and `README.md` are in place, open your terminal (or the terminal in VS Code), navigate to your project folder, and run these commands:

1.  **Initialize the repository:**
    ```bash
    git init
    ```
2.  **Add all files (the `.gitignore` will automatically block the `data/` folder):**
    ```bash
    git add .
    ```
3.  **Commit your changes:**
    ```bash
    git commit -m "Initial commit: Setup project structure, ignore data, add README"
    ```
4.  **Link to GitHub and Push:**
    *(First, go to github.com and create a new, empty repository. GitHub will give you a URL for it).*
    ```bash
    git branch -M main
    git remote add origin <YOUR-GITHUB-REPO-URL-HERE>
    git push -u origin main
    ```

Once you do this, your teammate can clone the repo, read the README, download the Zindi data to their local machine, and you can both work on the Python scripts simultaneously!

Would you like me to go ahead and write that `src/preprocess.py` script now so you have the bounding box logic ready to push to your new repo?