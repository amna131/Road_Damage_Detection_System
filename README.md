# AI-Powered Road Damage Detection and Maintenance Recommendation System

## Project Overview
This project detects road damage using deep learning and aims to provide maintenance recommendations.

## Dataset
- Dataset: RDD2022
- Region: India
- Classes:
  - Longitudinal Crack
  - Transverse Crack
  - Alligator Crack
  - Pothole

## Completed Work
- Dataset analysis and preparation.
- Conversion of annotations into YOLO format.
- Training and validation split.
- YOLO11n training for 30 epochs.
- Prediction testing and error analysis.

## Initial Model Results
- Precision: 0.381
- Recall: 0.323
- mAP50: 0.300
- mAP50–95: 0.131

## Technologies
Python, YOLO11n, PyTorch, OpenCV, Google Colab and Streamlit.

## Future Work
- Improve model performance.
- Train and compare a baseline model.
- Develop the Streamlit interface.
- Integrate RAG and Gemini agent.
- Generate inspection reports.