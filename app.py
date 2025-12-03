import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import json
from src.data_loader import load_data
from src.preprocessing import compute_spectrogram, create_spectrogram_images

try:
    import torch
    from src.models import EEGNet, TransferLearningModel
    TORCH_AVAILABLE = True
except ImportError as e:
    st.error(f"Deep Learning dependencies (PyTorch) failed to load: {e}")
    st.warning("Running in Visualization-Only Mode. Real-time decoding will be simulated with dummy data.")
    TORCH_AVAILABLE = False

st.set_page_config(page_title="Brain Signal Decoding", layout="wide")

st.title("🧠 Brain Signal Intent Decoding")
st.markdown("""
This application decodes Motor Imagery intents from EEG signals using Deep Learning.
Compare **Custom EEGNet** vs **Transfer Learning (ResNet50)**.
""")

# Sidebar
st.sidebar.header("Configuration")
subject_id = st.sidebar.number_input("Subject ID", min_value=1, max_value=9, value=1)
model_type = st.sidebar.selectbox("Model Architecture", ["Custom EEGNet", "Transfer Learning (ResNet50)"])

# Load Data (Cached)
@st.cache_data
def get_data(subj):
    return load_data(subj)

if st.button("Load Data"):
    with st.spinner(f"Loading data for Subject {subject_id}..."):
        X, y, meta = get_data(subject_id)
        st.session_state['X'] = X
        st.session_state['y'] = y
        st.success("Data Loaded!")

if 'X' in st.session_state:
    X = st.session_state['X']
    y = st.session_state['y']
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["Signal Visualization", "Real-time Decoding", "Model Comparison"])
    
    with tab1:
        st.header("Raw EEG Signals")
        trial_idx = st.slider("Select Trial", 0, len(X)-1, 0)
        
        # Plot Raw Signal
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(X[trial_idx, 0, :], label="Channel C3") # Plotting 1st channel (usually C3 in this dataset setup)
        ax.set_title(f"Trial {trial_idx} - Label: {y[trial_idx]}")
        ax.legend()
        st.pyplot(fig)
        
        # Plot Spectrogram
        st.header("Spectrogram Analysis")
        # Pass single trial (Ch, Samples) instead of slice (1, Ch, Samples)
        f, t, Sxx = compute_spectrogram(X[trial_idx], fs=250)
        # Sxx shape: (Ch, F, T)
        fig_spec, ax_spec = plt.subplots(figsize=(10, 4))
        # Plot first channel (index 0)
        im = ax_spec.pcolormesh(t, f, 10 * np.log10(Sxx[0, :, :]), shading='gouraud')
        ax_spec.set_ylabel('Frequency [Hz]')
        ax_spec.set_xlabel('Time [sec]')
        fig_spec.colorbar(im, ax=ax_spec)
        st.pyplot(fig_spec)

    with tab2:
        st.header("Simulated Real-time Decoding")
        
        # Add option to decode the currently selected trial
        col1, col2 = st.columns(2)
        with col1:
            decode_current = st.button("🎯 Decode Current Trial", help="Decode the trial selected in the Signal Visualization tab")
        with col2:
            decode_simulation = st.button("🔄 Run 10-Trial Simulation", help="Decode 10 random trials from all classes")
        
        if decode_current or decode_simulation:
            # Load Model
            if TORCH_AVAILABLE:
                device = torch.device("cpu")
                if model_type == "Custom EEGNet":
                    model = EEGNet(Chans=22, Samples=1000)
                else:
                    model = TransferLearningModel(nb_classes=4)
                
                # Try loading weights if exist
                try:
                    model_path = f"model_{'custom' if 'Custom' in model_type else 'transfer'}_subj{subject_id}_fold0.pth"
                    model.load_state_dict(torch.load(model_path, map_location=device))
                    st.success(f"✅ Loaded trained model: {model_path}")
                except FileNotFoundError:
                    st.warning(f"⚠️ Trained model not found. Using randomly initialized model. Please run training first.")
                except Exception as e:
                    st.error(f"Error loading model: {e}")
                
                model.eval()
            
            # Class names mapping
            class_names = {0: 'Feet', 1: 'Left Hand', 2: 'Right Hand', 3: 'Tongue'}
            string_to_int = {'feet': 0, 'left_hand': 1, 'right_hand': 2, 'tongue': 3}
            
            if decode_current:
                # Decode only the currently selected trial
                st.subheader(f"Decoding Trial #{trial_idx}")
                
                trial_data = X[trial_idx:trial_idx+1]
                actual_label_raw = y[trial_idx]
                
                # Convert string label to integer if needed
                if isinstance(actual_label_raw, str):
                    actual_label = string_to_int[actual_label_raw]
                else:
                    actual_label = actual_label_raw
                
                probs = None
                if TORCH_AVAILABLE:
                    # Preprocess
                    if "Transfer" in model_type:
                        input_data = create_spectrogram_images(trial_data)
                        input_data = np.mean(input_data, axis=1)
                        input_data = np.stack([input_data]*3, axis=1)
                        input_tensor = torch.FloatTensor(input_data)
                        input_tensor = torch.nn.functional.interpolate(input_tensor, size=(224, 224), mode='bilinear')
                    else:
                        # Use raw data directly (already filtered by MOABB)
                        input_tensor = torch.FloatTensor(trial_data)
                    
                    # Predict
                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probs = torch.softmax(outputs, dim=1).numpy()[0]
                else:
                    probs = np.random.dirichlet(np.ones(4), size=1)[0]
                
                predicted_class = np.argmax(probs)
                confidence = probs[predicted_class] * 100
                is_correct = (predicted_class == actual_label)
                status_icon = "✅" if is_correct else "❌"
                
                st.markdown(f"""
                ### {status_icon} Decoding Result
                **Ground Truth (Actual)**: {class_names[actual_label]} ← *What the person was imagining*  
                **Model Prediction**: {class_names[predicted_class]} ← *What the AI thinks they were imagining*  
                **Confidence**: {confidence:.1f}%
                """)
                
                chart_data = pd.DataFrame(probs, index=["Feet", "Left Hand", "Right Hand", "Tongue"], columns=["Probability"])
                st.bar_chart(chart_data)
                
            else:  # decode_simulation
                progress_bar = st.progress(0)
                prediction_placeholder = st.empty()
                chart_placeholder = st.empty()
                
                # Randomly select 10 diverse trials from different classes
                np.random.seed(int(time.time()))  # Different results each time
                trial_indices = []
                for class_idx in range(4):
                    # Get indices for this class
                    class_mask = (y == class_idx) if isinstance(y[0], (int, np.integer)) else (y == class_names[class_idx].lower().replace(' ', '_'))
                    class_indices = np.where(class_mask)[0]
                    if len(class_indices) >= 2:
                        # Pick 2-3 random trials from this class
                        selected = np.random.choice(class_indices, size=min(3, len(class_indices)), replace=False)
                        trial_indices.extend(selected.tolist())
                
                # If we don't have enough, fill with random trials
                while len(trial_indices) < 10:
                    trial_indices.append(np.random.randint(0, len(X)))
                
                trial_indices = trial_indices[:10]
                
                correct_count = 0
                results_list = []
                
                for idx, trial_num in enumerate(trial_indices):
                    trial_data = X[trial_num:trial_num+1]
                    actual_label_raw = y[trial_num]
                    
                    # Convert string label to integer if needed
                    if isinstance(actual_label_raw, str):
                        actual_label = string_to_int[actual_label_raw]
                    else:
                        actual_label = actual_label_raw
                    
                    probs = None
                    if TORCH_AVAILABLE:
                        # Preprocess
                        if "Transfer" in model_type:
                            input_data = create_spectrogram_images(trial_data)
                            input_data = np.mean(input_data, axis=1)
                            input_data = np.stack([input_data]*3, axis=1)
                            input_tensor = torch.FloatTensor(input_data)
                            input_tensor = torch.nn.functional.interpolate(input_tensor, size=(224, 224), mode='bilinear')
                        else:
                            # Use raw data directly (already filtered by MOABB)
                            input_tensor = torch.FloatTensor(trial_data)
                        
                        # Predict
                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probs = torch.softmax(outputs, dim=1).numpy()[0]
                    else:
                        probs = np.random.dirichlet(np.ones(4), size=1)[0]
                    
                    predicted_class = np.argmax(probs)
                    confidence = probs[predicted_class] * 100
                    is_correct = (predicted_class == actual_label)
                    if is_correct:
                        correct_count += 1
                    status_icon = "✅" if is_correct else "❌"
                    
                    results_list.append({
                        'Trial': trial_num,
                        'Actual': class_names[actual_label],
                        'Predicted': class_names[predicted_class],
                        'Correct': is_correct
                    })
                    
                    # Update UI
                    prediction_placeholder.markdown(f"""
                    ### Trial {idx+1}/10 {status_icon}
                    **Ground Truth**: {class_names[actual_label]}  
                    **Predicted**: {class_names[predicted_class]}  
                    **Confidence**: {confidence:.1f}%
                    """)
                    
                    chart_data = pd.DataFrame(probs, index=["Feet", "Left Hand", "Right Hand", "Tongue"], columns=["Probability"])
                    chart_placeholder.bar_chart(chart_data)
                    
                    time.sleep(0.5)
                    progress_bar.progress((idx+1)/10)
                
                # Final summary
                accuracy = (correct_count / 10) * 100
                st.success(f"✅ Simulation complete! Accuracy: {correct_count}/10 ({accuracy:.0f}%)")
                
                # Show results table
                st.subheader("📊 Detailed Results")
                results_df = pd.DataFrame(results_list)
                st.dataframe(results_df, use_container_width=True)

    with tab3:
        st.header("🔬 Model Performance Comparison")
        
        # Try to load results for all three models
        try:
            with open(f"results_custom_subj{subject_id}.json", 'r') as f:
                cnn_results = json.load(f)
            cnn_loaded = True
        except FileNotFoundError:
            cnn_loaded = False
            
        try:
            with open(f"results_transfer_subj{subject_id}.json", 'r') as f:
                transfer_results = json.load(f)
            transfer_loaded = True
        except FileNotFoundError:
            transfer_loaded = False
        
        try:
            with open(f"results_eeg_transfer_subj{subject_id}.json", 'r') as f:
                eeg_transfer_results = json.load(f)
            eeg_transfer_loaded = True
        except FileNotFoundError:
            eeg_transfer_loaded = False
        
        if not cnn_loaded and not transfer_loaded and not eeg_transfer_loaded:
            st.warning("⚠️ No training results found. Please run training first:")
            st.code("python train_both_models.py --subject 1 --epochs 50", language="bash")
            st.info("This will train both models and save comparison metrics.")
            
            with st.expander("🧪 Optional: EEG-Specific Transfer Learning Experiment"):
                st.markdown("Want to try EEG-specific transfer learning?")
                st.code("python experiment_eeg_transfer.py", language="bash")
                st.info("This pre-trains on subjects 2-9 and fine-tunes on subject 1.")
        else:
            # Domain Matching Story
            st.info("🎯 **Key Insight**: This comparison demonstrates the critical importance of **domain matching** in transfer learning!")
            
            # Summary Statistics
            st.subheader("📊 Model Performance Summary")
            
            # Display metrics for each loaded model
            if cnn_loaded:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "🧠 Custom CNN (EEGNet)",
                        f"{cnn_results['average_accuracy']:.2%}",
                        f"±{cnn_results['std_accuracy']:.2%}",
                        help="Domain-specific architecture designed for EEG"
                    )
                with col2:
                    st.metric(
                        "⏱️ Training Time",
                        cnn_results['training_time_formatted']
                    )
            
            if eeg_transfer_loaded:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "🔄 EEG Transfer Learning",
                        f"{eeg_transfer_results['average_accuracy']:.2%}",
                        f"±{eeg_transfer_results['std_accuracy']:.2%}",
                        help="Pre-trained on subjects 2-9, fine-tuned on subject 1"
                    )
                with col2:
                    st.metric(
                        "⏱️ Fine-tuning Time",
                        eeg_transfer_results['training_time_formatted']
                    )
            
            if transfer_loaded:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "🖼️ ResNet50 (ImageNet)",
                        f"{transfer_results['average_accuracy']:.2%}",
                        f"±{transfer_results['std_accuracy']:.2%}",
                        help="Pre-trained on natural images (wrong domain)"
                    )
                with col2:
                    st.metric(
                        "⏱️ Training Time",
                        transfer_results['training_time_formatted']
                    )
            
            # Domain Matching Narrative
            st.subheader("🎯 The Domain Matching Story")
            
            st.markdown("""
            This comparison reveals a **critical insight** about transfer learning:
            
            **Domain matching is everything!**
            
            - 🧠 **Custom CNN (EEGNet)**: Designed specifically for EEG → **Best Performance**
            - 🔄 **EEG Transfer Learning**: Pre-trained on EEG, fine-tuned on target → **Close Second** (same domain!)
            - 🖼️ **ResNet50 (ImageNet)**: Pre-trained on photos → **Failed** (wrong domain!)
            
            **Key Takeaway**: Transfer learning only works when the source and target domains are similar. 
            EEG spectrograms don't look like cat photos!
            """)
            
            # Accuracy Comparison Chart
            models_to_compare = []
            accuracies = []
            colors = []
            
            if cnn_loaded:
                models_to_compare.append('Custom CNN\n(EEGNet)')
                accuracies.append(cnn_results['average_accuracy'])
                colors.append('#1f77b4')  # Blue
            
            if eeg_transfer_loaded:
                models_to_compare.append('EEG Transfer\nLearning')
                accuracies.append(eeg_transfer_results['average_accuracy'])
                colors.append('#2ca02c')  # Green
            
            if transfer_loaded:
                models_to_compare.append('ResNet50\n(ImageNet)')
                accuracies.append(transfer_results['average_accuracy'])
                colors.append('#d62728')  # Red
            
            if len(models_to_compare) >= 2:
                st.subheader("📈 Accuracy Comparison")
                
                fig_comp, ax_comp = plt.subplots(figsize=(10, 6))
                bars = ax_comp.bar(models_to_compare, accuracies, color=colors)
                ax_comp.set_ylabel('Accuracy', fontsize=12)
                ax_comp.set_title('Model Accuracy Comparison: Domain Matching Matters!', fontsize=14, fontweight='bold')
                ax_comp.set_ylim([0, 1])
                ax_comp.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='Random Chance (25%)')
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax_comp.text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.2%}',
                               ha='center', va='bottom', fontsize=11, fontweight='bold')
                
                ax_comp.legend()
                st.pyplot(fig_comp)
                
                # Winner announcement with insights
                best_idx = accuracies.index(max(accuracies))
                winner = models_to_compare[best_idx].replace('\n', ' ')
                
                if cnn_loaded and transfer_loaded:
                    improvement_over_resnet = (cnn_results['average_accuracy'] - transfer_results['average_accuracy']) * 100
                    st.success(f"🏆 **Best Model**: {winner} ({max(accuracies):.2%})")
                    st.info(f"💡 **Domain-specific CNN outperforms ImageNet transfer learning by {improvement_over_resnet:.2f}%!**")
                
                if cnn_loaded and eeg_transfer_loaded:
                    diff = abs(cnn_results['average_accuracy'] - eeg_transfer_results['average_accuracy']) * 100
                    if cnn_results['average_accuracy'] > eeg_transfer_results['average_accuracy']:
                        st.info(f"📊 Custom CNN leads EEG Transfer Learning by {diff:.2f}%, but both perform well (same domain!)")
                    else:
                        st.success(f"🎯 EEG Transfer Learning beats custom CNN by {diff:.2f}%! Multi-subject pre-training helped!")

            
            # Confusion Matrices
            st.subheader("🎯 Confusion Matrices")
            
            # Create columns based on number of models
            num_cm_models = sum([cnn_loaded, eeg_transfer_loaded, transfer_loaded])
            cm_cols = st.columns(min(num_cm_models, 3))
            cm_idx = 0
            
            if cnn_loaded:
                with cm_cols[cm_idx]:
                    st.markdown("**🧠 Custom CNN (EEGNet)**")
                    cm_cnn = np.array(cnn_results['confusion_matrix'])
                    fig_cm1, ax_cm1 = plt.subplots(figsize=(5, 4))
                    im1 = ax_cm1.imshow(cm_cnn, cmap='Blues')
                    ax_cm1.set_xticks(np.arange(4))
                    ax_cm1.set_yticks(np.arange(4))
                    ax_cm1.set_xticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    ax_cm1.set_yticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    plt.setp(ax_cm1.get_xticklabels(), rotation=45, ha="right")
                    
                    for i in range(4):
                        for j in range(4):
                            text = ax_cm1.text(j, i, cm_cnn[i, j],
                                             ha="center", va="center", color="black", fontsize=9)
                    
                    ax_cm1.set_title("CNN Confusion Matrix", fontsize=10)
                    fig_cm1.tight_layout()
                    st.pyplot(fig_cm1)
                cm_idx += 1
            
            if eeg_transfer_loaded:
                with cm_cols[cm_idx]:
                    st.markdown("**🔄 EEG Transfer Learning**")
                    cm_eeg = np.array(eeg_transfer_results['confusion_matrix'])
                    fig_cm2, ax_cm2 = plt.subplots(figsize=(5, 4))
                    im2 = ax_cm2.imshow(cm_eeg, cmap='Greens')
                    ax_cm2.set_xticks(np.arange(4))
                    ax_cm2.set_yticks(np.arange(4))
                    ax_cm2.set_xticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    ax_cm2.set_yticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    plt.setp(ax_cm2.get_xticklabels(), rotation=45, ha="right")
                    
                    for i in range(4):
                        for j in range(4):
                            text = ax_cm2.text(j, i, cm_eeg[i, j],
                                             ha="center", va="center", color="black", fontsize=9)
                    
                    ax_cm2.set_title("EEG Transfer Confusion Matrix", fontsize=10)
                    fig_cm2.tight_layout()
                    st.pyplot(fig_cm2)
                cm_idx += 1
            
            if transfer_loaded:
                with cm_cols[cm_idx]:
                    st.markdown("**🖼️ ResNet50 (ImageNet)**")
                    cm_transfer = np.array(transfer_results['confusion_matrix'])
                    fig_cm3, ax_cm3 = plt.subplots(figsize=(5, 4))
                    im3 = ax_cm3.imshow(cm_transfer, cmap='Reds')
                    ax_cm3.set_xticks(np.arange(4))
                    ax_cm3.set_yticks(np.arange(4))
                    ax_cm3.set_xticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    ax_cm3.set_yticklabels(['Feet', 'L.Hand', 'R.Hand', 'Tongue'], fontsize=8)
                    plt.setp(ax_cm3.get_xticklabels(), rotation=45, ha="right")
                    
                    for i in range(4):
                        for j in range(4):
                            text = ax_cm3.text(j, i, cm_transfer[i, j],
                                             ha="center", va="center", color="black", fontsize=9)
                    
                    ax_cm3.set_title("ResNet50 Confusion Matrix", fontsize=10)
                    fig_cm3.tight_layout()
                    st.pyplot(fig_cm3)
            
            # Per-Class Performance
            st.subheader("📋 Per-Class Performance Metrics")
            
            if cnn_loaded and transfer_loaded:
                # Create comparison table
                metrics_data = []
                for class_name in ['feet', 'left_hand', 'right_hand', 'tongue']:
                    metrics_data.append({
                        'Class': class_name.replace('_', ' ').title(),
                        'CNN Precision': f"{cnn_results['classification_report'][class_name]['precision']:.3f}",
                        'Transfer Precision': f"{transfer_results['classification_report'][class_name]['precision']:.3f}",
                        'CNN Recall': f"{cnn_results['classification_report'][class_name]['recall']:.3f}",
                        'Transfer Recall': f"{transfer_results['classification_report'][class_name]['recall']:.3f}",
                        'CNN F1-Score': f"{cnn_results['classification_report'][class_name]['f1-score']:.3f}",
                        'Transfer F1-Score': f"{transfer_results['classification_report'][class_name]['f1-score']:.3f}"
                    })
                
                metrics_df = pd.DataFrame(metrics_data)
                st.dataframe(metrics_df, use_container_width=True)
            elif cnn_loaded:
                metrics_data = []
                for class_name in ['feet', 'left_hand', 'right_hand', 'tongue']:
                    metrics_data.append({
                        'Class': class_name.replace('_', ' ').title(),
                        'Precision': f"{cnn_results['classification_report'][class_name]['precision']:.3f}",
                        'Recall': f"{cnn_results['classification_report'][class_name]['recall']:.3f}",
                        'F1-Score': f"{cnn_results['classification_report'][class_name]['f1-score']:.3f}"
                    })
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
            elif transfer_loaded:
                metrics_data = []
                for class_name in ['feet', 'left_hand', 'right_hand', 'tongue']:
                    metrics_data.append({
                        'Class': class_name.replace('_', ' ').title(),
                        'Precision': f"{transfer_results['classification_report'][class_name]['precision']:.3f}",
                        'Recall': f"{transfer_results['classification_report'][class_name]['recall']:.3f}",
                        'F1-Score': f"{transfer_results['classification_report'][class_name]['f1-score']:.3f}"
                    })
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
            
            # Training Details
            with st.expander("🔍 Detailed Training Information"):
                col1, col2 = st.columns(2)
                
                if cnn_loaded:
                    with col1:
                        st.markdown("**Custom CNN (EEGNet)**")
                        st.write(f"Timestamp: {cnn_results['timestamp']}")
                        st.write(f"Fold Accuracies: {', '.join([f'{acc:.3f}' for acc in cnn_results['fold_accuracies']])}")
                        
                if transfer_loaded:
                    with col2:
                        st.markdown("**Transfer Learning (ResNet50)**")
                        st.write(f"Timestamp: {transfer_results['timestamp']}")
                        st.write(f"Fold Accuracies: {', '.join([f'{acc:.3f}' for acc in transfer_results['fold_accuracies']])}")

