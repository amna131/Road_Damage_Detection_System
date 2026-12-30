# AI Powered Road Damage Detection System

A Streamlit app that detects road damage in images using YOLO11n and gives preliminary maintenance guidance.

## Features
* Detection of 7 damage classes
* Adjustable confidence threshold
* Original and detected images side by side
* Preliminary maintenance priority and recommendations
* Guideline search (TF IDF retrieval)
* AI advice from a Gemini agent
* Downloadable PDF report

## Classes
Alligator, Edge Cracking, Longitudinal, PotHole, Ravelling, Rutting, Striping

## Tools Used
Python, Ultralytics YOLO11, Streamlit, scikit learn, Google Gemini, FPDF, Google Colab

## Dataset
[Road Crack Detection, version 1](https://universe.roboflow.com/projects-jszvc/road-crack-detection-htnrb/dataset/1) from Roboflow Universe (CC BY 4.0).

## Training
YOLO11n, 30 epochs, image size 640, batch 8, on a Google Colab T4 GPU.

## Test Results
* Precision: 43.4%
* Recall: 37.5%
* mAP@50: 38.3%
* mAP@50 to 95: 17.7%

One test image was removed before evaluation.

## Project Structure
```
Road_Damage_Detection_System/
    app.py
    guidelines.py
    requirements.txt
    README.md
    models/
        road_crack_yolo11n_best.pt
    notebooks/
    results/
```

## How to Run
```bash
git clone https://github.com/amna131/Road_Damage_Detection_System.git
cd Road_Damage_Detection_System
pip install -r requirements.txt
streamlit run app.py
```
Enter your Gemini API key in the sidebar to use AI advice.

## Limitations
* The model can miss damage and give false detections.
* Guidelines are mostly from US road agencies.
* Results are not a professional inspection.

## Future Work
* Train YOLO11s for up to 100 epochs
* Add more data for weak classes
* Compare with an SSD MobileNet baseline