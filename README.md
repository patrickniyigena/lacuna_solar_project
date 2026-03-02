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
git clone https://github.com/patrickniyigena/lacuna_solar_project_group4.git
cd lacuna_solar_project
pip install -r requirements.txt
