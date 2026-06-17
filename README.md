---
title: Bird Sound Classification
emoji: 🦅
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

# 🦅 Environmental Bird Sound Classification System - AI Bird Classifier

Graduation Project for Bachelor of Science in Information Technology (Data Science & Artificial Intelligence Specialization) at the **University of Science, VNU-HCM (HCMUS)**.

This system combines Digital Signal Processing (DSP) and Deep Learning techniques to classify 264 distinct bird species based on their vocalizations.

---

## 🌟 Web Application Features
- **Intuitive Audio Upload:** Supports popular audio formats including `.wav`, `.mp3`, and `.ogg`.
- **Integrated Audio Player:** Play and listen to the uploaded audio files directly on the page.
- **Mel-Spectrogram Extraction:** Automatically converts raw waveforms into a `128 x 256` Mel-Spectrogram image using the exact DSP configuration optimized for this project.
- **Real-Time Classification:** Instantly predicts bird species with probability confidence scores (%) and corresponding class-specific F1-Scores.

---

## 🏗️ AI Model Architecture (Hybrid EfficientNet-B7 + LSTM)
1. **Digital Signal Processing (DSP):**
   - Sample Rate: `32,000 Hz`
   - Input Image Size: `128 x 256` (1 grayscale channel)
   - Feature Extraction via `Librosa` with `n_fft = 2048` and `hop_length = 619`.
2. **Visual Feature Extraction:** Uses the state-of-the-art `EfficientNet-B7` CNN integrated with a Channel and Spatial Attention Module (CBAM) mechanism.
3. **Sequential Modeling:** Utilizes a Bidirectional `LSTM` network to capture temporal patterns across the bird call sequences.

---

## 💻 Local Setup & Execution Guide

### 1. Install Required Dependencies
Open your Terminal/Command Prompt in the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Application
Execute the following command:
```bash
streamlit run streamlit_app.py
```
The application will automatically open in your default browser at: `http://localhost:8501`.

*Memory Allocation Note:* The EfficientNet-B7 model is large (model weights file ~640MB) and may exceed system RAM allocations on some local setups. The application features an **intelligent Fallback mechanism** (Demo/Simulation mode) that automatically activates under low-memory conditions, allowing you to test the user interface and processing workflow smoothly.

---

## 🚀 Cloud Deployment (Hugging Face Spaces)
You can deploy this application online for free on Hugging Face Spaces to showcase it in your portfolio:

1. Create a free account on [Hugging Face](https://huggingface.co/).
2. Create a new Space:
   - Select **SDK: Streamlit**.
   - Choose the free Basic CPU hardware configuration.
3. Upload the project files including:
   - The `Zip/` directory (containing the `.h5` model weights and `.csv` mapping files).
   - `streamlit_app.py`
   - `requirements.txt`
4. Hugging Face will automatically install the requirements and launch your application online!
