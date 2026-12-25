\# 🫁 Chest X-Ray AI - COVID \& Pneumonia Detection



Custom CNN from Scratch for Chest X-Ray Classification using CLAHE Preprocessing.



\## 🎯 Results

\- \*\*Test Accuracy: 87.48%\*\*

\- \*\*Classes:\*\* COVID-19, Normal, Pneumonia

\- \*\*Dataset:\*\* COVID-19 Radiography Database

\- \*\*Split:\*\* 70% Train / 15% Val / 15% Test



\## 🏗️ Model Architecture

\- Custom CNN - 4 Convolutional Blocks (From Scratch, No Pretrained)

\- Input: 224x224 Grayscale

\- Preprocessing: CLAHE (8x8) + Resize + Normalize

\- Augmentation: Horizontal Flip + Rotation 10°

\- Optimizer: Adam, Loss: CrossEntropy



\## 📁 Project Structure

Chest\_XRay\_Project/

├── best\_model.pth      # Trained Weights (87.48%)

├── model.py            # CNN Architecture

├── train.py            # Training Code

├── app.py              # Streamlit App

├── requirements.txt    # Dependencies





\## 🚀 How to Run

```bash

pip install -r requirements.txt

streamlit run app.py



✨ Features

🔍 Diagnosis with Confidence %

🔥 Grad-CAM Heatmap - Visual Explanationℹ️ 

Model Info Page



🧪 Grad-CAM

COVID-19: Diffuse Heatmap (Whole Lung)

Pneumonia: Localized Heatmap (One Spot)

Normal: No Significant Activation



👨‍💻 Team - 8 Members

1-Dataset \& Preprocessing

2-Model Architecture

3-Training \& Tuning

4-Evaluation

5-Grad-CAM

6-Streamlit App

7-Presentation \& Demo

8-Report \& GitHub


## 📥 Download Trained Model (best_model.pth)

The trained model (50 MB) is hosted on Google Drive because GitHub doesn't allow files > 25 MB.

**Download Link:**
[⬇️ Download best_model.pth from Google Drive](https://drive.google.com/file/d/1qGkikEOPPuctUtGxcL6De5WdxCRFF-zY/view?usp=drive_link)

After downloading, put `best_model.pth` in the same folder as `app.py`, then run:
```bash
streamlit run app.py
```







