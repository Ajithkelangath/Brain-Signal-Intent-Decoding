# Brain Signal Decoding - Data Explanation for Beginners

## What is This Project About?

Imagine you could control a computer or a robotic arm just by **thinking** about moving your hand, without actually moving it. This project is a step toward that goal. We're using **brain signals** (EEG) to detect what movement a person is **imagining** in their mind.

---

## Input Data: What Goes Into the Model?

### 1. **EEG Signals (Brain Waves)**

**What is EEG?**
- EEG stands for **Electroencephalography**.
- It's a way to measure the **electrical activity** in your brain using sensors placed on your scalp.
- Think of it like a microphone that "listens" to your brain's electrical chatter.

**What does the raw data look like?**
- **22 channels**: We have 22 sensors placed at different spots on the head (like C3, C4, Cz - these are just location codes).
- **1000 time points**: Each trial records brain activity for 4 seconds at 250 samples per second (250 Hz × 4 seconds = 1000 points).
- **Shape**: For one trial, the data is a 2D array: `(22 channels, 1000 time points)`.

**Analogy**: 
Imagine 22 microphones recording sound waves from different parts of a concert hall. Each microphone captures 1000 "snapshots" of sound over 4 seconds. That's what EEG data is like, but for brain waves instead of sound.

**What you see in the app**:
- **Raw EEG Signal Plot**: A wiggly line showing voltage changes over time from one sensor.
- The x-axis is time (in samples or seconds).
- The y-axis is voltage (in microvolts, µV).

---

### 2. **Labels (What the Person Was Imagining)**

Each trial has a **label** that tells us what movement the person was imagining:

| Label | Meaning |
|-------|---------|
| 0 | **Left Hand** - Imagining moving their left hand |
| 1 | **Right Hand** - Imagining moving their right hand |
| 2 | **Feet** - Imagining moving their feet |
| 3 | **Tongue** - Imagining moving their tongue |

**Important**: The person is **NOT actually moving**. They are just **thinking** about the movement. The brain still produces detectable patterns even without physical movement.

---

### 3. **Spectrograms (Frequency View of Brain Signals)**

**What is a spectrogram?**
- Instead of looking at raw voltage over time, we can look at **which frequencies** are present in the signal.
- Brain waves have different "rhythms" (like Alpha waves ~8-13 Hz, Beta waves ~13-30 Hz).
- A spectrogram is like a **heat map** showing which frequencies are strong at each moment in time.

**What you see in the app**:
- **Spectrogram Plot**: A colorful 2D image.
  - **X-axis**: Time (seconds)
  - **Y-axis**: Frequency (Hz)
  - **Color**: Intensity (brighter = stronger signal at that frequency)

**Why use spectrograms?**
- Different imagined movements create different frequency patterns.
- For example, imagining left hand movement might increase activity in the 8-12 Hz range over certain brain areas.

---

## How the Data is Processed

### Step 1: Filtering
- We apply a **bandpass filter** (4-38 Hz) to remove noise and focus on the brain wave frequencies that matter for motor imagery.

### Step 2: Normalization
- We scale the data so all values are in a similar range, which helps the neural network learn better.

### Step 3: Feature Extraction
- **For Custom CNN (EEGNet)**: We use the raw time-series data directly.
- **For Transfer Learning (ResNet)**: We convert the EEG into spectrogram images, then resize them to 224×224 pixels (the input size ResNet expects).

---

## Output Data: What the Model Predicts

### The Model's Job
The model looks at the EEG data from one trial and tries to **guess which of the 4 movements** the person was imagining.

### Output Format
The model outputs **4 probability scores**, one for each class:

| Class | Probability | Meaning |
|-------|-------------|---------|
| Left Hand | 0.65 | 65% confident it's "Left Hand" |
| Right Hand | 0.10 | 10% confident it's "Right Hand" |
| Feet | 0.20 | 20% confident it's "Feet" |
| Tongue | 0.05 | 5% confident it's "Tongue" |

**The prediction**: The class with the **highest probability** wins. In this example, the model predicts **"Left Hand"**.

### What You See in the Browser

#### Tab 1: Signal Visualization
- **Raw EEG Plot**: Shows the voltage from one sensor over time.
- **Spectrogram**: Shows the frequency content of the signal as a heat map.

#### Tab 2: Real-time Decoding Simulation
- Click "Start Simulation" to see the model make predictions on 10 trials in a row.
- **Bar Chart**: Shows the 4 probability scores for each trial.
- **Predicted Class**: The movement the model thinks the person was imagining.

#### Tab 3: Model Comparison
- (Placeholder for future work) Will show accuracy comparisons between EEGNet and ResNet.

---

## The Two Models We're Comparing

### 1. **EEGNet (Custom CNN)**
- A specialized neural network designed specifically for EEG data.
- Uses **depthwise convolutions** to efficiently process multi-channel brain signals.
- **Input**: Raw EEG (22 channels × 1000 time points)
- **Output**: 4 class probabilities

### 2. **ResNet50 (Transfer Learning)**
- A famous image classification model originally trained on photos (ImageNet).
- We **adapt it** to work with EEG by converting brain signals into spectrogram images.
- **Input**: Spectrogram image (3 channels × 224 × 224 pixels)
- **Output**: 4 class probabilities

**Why compare them?**
- EEGNet is optimized for EEG but has fewer parameters.
- ResNet is powerful but wasn't designed for brain signals.
- We want to see which approach works better for this task.

---

## Dataset Summary

- **Name**: BCI Competition IV 2a
- **Subjects**: 9 people
- **Trials per subject**: ~576 (288 per session × 2 sessions)
- **Classes**: 4 (Left Hand, Right Hand, Feet, Tongue)
- **Sampling Rate**: 250 Hz
- **Trial Duration**: 4 seconds

---

## Key Takeaways

1. **Input**: Brain waves (EEG) recorded from 22 sensors on the scalp while a person imagines moving.
2. **Output**: A prediction of which movement (Left Hand, Right Hand, Feet, Tongue) they were imagining.
3. **Goal**: Build a brain-computer interface that can "read your mind" (at least for simple movement intentions).
4. **Applications**: Helping paralyzed people control wheelchairs, prosthetic limbs, or computers using only their thoughts.

---

## Questions You Might Have

**Q: Can this read all my thoughts?**
A: No! It can only detect very specific patterns related to imagined movements. It's not mind-reading in the sci-fi sense.

**Q: Why is accuracy not 100%?**
A: Brain signals are noisy and vary a lot between people and even between trials for the same person. 70-80% accuracy is considered good for this task.

**Q: What's the difference between the two models?**
A: EEGNet is custom-built for EEG and works directly on time-series data. ResNet is a general image classifier that we "trick" into working on brain data by converting signals to images (spectrograms).

**Q: What are those wiggly lines in the plots?**
A: Those are the raw voltage measurements from the EEG sensors. They show how the electrical activity in the brain changes over time.
