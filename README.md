# 🧠 Brain Signal Intent Decoding

**Deep Learning for Motor Imagery Classification using EEG**

This project demonstrates how to decode motor imagery intents from EEG brain signals using deep learning. It compares a custom EEGNet architecture with transfer learning approaches.

---

## 🎯 Project Overview

**Goal**: Classify which movement a person is *imagining* (not physically performing) based on their brain signals.

**Classes**:
- 🦶 Feet
- 👈 Left Hand  
- 👉 Right Hand
- 👅 Tongue

**Dataset**: BCI Competition IV 2a (Subject 1)
- 576 trials of 4-second EEG recordings
- 22 EEG channels
- 250 Hz sampling rate

---

## 📊 Model Performance

### Custom EEGNet (Domain-Specific)
- **Accuracy**: 73.96% ± 7.10%
- **Training Time**: ~20 minutes
- **Architecture**: Specialized CNN for EEG signals

### Transfer Learning (ResNet50 from ImageNet)
- **Accuracy**: ~25% (random chance)
- **Why it failed**: Wrong domain - natural images ≠ brain signals

### EEG Transfer Learning (Pre-trained on other subjects)
- **Accuracy**: ~74%
- **Shows**: Domain matching is critical!

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📱 Using the App

### Tab 1: Signal Visualization
- View raw EEG signals from any trial
- See spectrogram analysis (frequency content over time)
- Use the slider to explore different trials

### Tab 2: Real-time Decoding
- **🎯 Decode Current Trial**: Test the model on the trial you're viewing in Tab 1
- **🔄 Run 10-Trial Simulation**: See the model decode 10 random trials
- View prediction confidence and accuracy

### Tab 3: Model Comparison
- Compare performance across different models
- View confusion matrices
- See per-class metrics (precision, recall, F1-score)

---

## 🧪 Key Insights

### 1. Domain Matching Matters
Transfer learning from ImageNet **failed** because brain signals are fundamentally different from natural images. However, transfer learning from other EEG subjects **worked well** because the domain matches.

### 2. Left Hand vs Right Hand Confusion
The most common mistake is confusing Left Hand with Right Hand (29% of Left Hand trials misclassified as Right Hand). This is expected because the brain patterns are very similar.

### 3. Confidence ≠ Correctness
The model can be 76% confident and still wrong! The confidence score is based on pattern similarity, not actual certainty.

---

## 📁 Project Structure

```
Brain_Deep/
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── CODE_EXPLANATION.md             # Detailed code walkthrough
├── DATA_EXPLANATION.md             # Dataset and concepts explained
├── src/
│   ├── data_loader.py             # Load BCI Competition IV 2a data
│   ├── models.py                  # EEGNet and Transfer Learning models
│   ├── preprocessing.py           # Spectrogram generation
│   └── train.py                   # Training script
├── model_custom_subj1_fold0.pth   # Trained EEGNet model
├── results_custom_subj1.json      # Training results and metrics
└── ZERO_1/                        # Next-generation project (cross-session)
```

---

## 🎓 For Presentations

### Demo Flow:
1. **Show the problem**: Explain motor imagery and BCI applications
2. **Visualize the data**: Use Tab 1 to show raw EEG and spectrograms
3. **Live decoding**: Use Tab 2 to decode trials in real-time
4. **Discuss results**: Use Tab 3 to show model comparison and insights
5. **Key takeaway**: Domain matching is critical for transfer learning

### Expected Questions:
- **Q: Why only 73% accuracy?**  
  A: Brain signals are noisy and vary between trials. 70-80% is state-of-the-art for this task.

- **Q: Why did ResNet fail?**  
  A: It was pre-trained on photos (cats, dogs, cars), not brain signals. Wrong domain!

- **Q: What's the real-world application?**  
  A: Brain-computer interfaces for paralyzed patients, VR control, assistive technology.

---

## 🔬 Technical Details

### EEGNet Architecture
- Depthwise separable convolutions
- Temporal and spatial filtering
- Designed specifically for EEG signals
- ~36KB model size

### Training Details
- 5-fold cross-validation
- Early stopping (patience=5)
- Adam optimizer (lr=0.001)
- Cross-entropy loss

### Preprocessing
- Bandpass filter: 4-38 Hz (via MOABB)
- No additional normalization (raw filtered data)
- Spectrograms for transfer learning only

---

## 📚 Learn More

- **CODE_EXPLANATION.md**: Line-by-line code walkthrough
- **DATA_EXPLANATION.md**: Beginner-friendly explanation of EEG and motor imagery
- **ZERO_1/**: Next project focusing on cross-session robustness

---

## 🎯 Future Work (ZERO_1 Project)

The next phase focuses on **cross-session robustness** - making BCIs work consistently across days/weeks:
- Multi-session dataset (5 sessions per subject)
- Domain adaptation techniques
- Goal: Practical full-dive VR applications

---

## 📝 Citation

Dataset: BCI Competition IV 2a (2008)  
Model: EEGNet (Lawhern et al., 2018)  
Framework: PyTorch, Streamlit, MOABB

---

**Built with ❤️ for advancing Brain-Computer Interfaces**
