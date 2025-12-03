import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import numpy as np
import json
import time
from datetime import datetime
import argparse
import os
import sys

# Add parent directory to path to allow imports from both locations
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data
from src.preprocessing import create_spectrogram_images
from src.models import EEGNet, TransferLearningModel

def train_model(model_type, subject_id, epochs=20, batch_size=32, lr=0.001):
    # Track training start time
    start_time = time.time()
    # Load Data
    X, y, _ = load_data(subject_id)
    
    # Preprocessing based on model type
    if model_type == 'transfer':
        print("Generating spectrograms for Transfer Learning...")
        X_processed = create_spectrogram_images(X)
        # Resize/Normalize for ResNet (simplified here, ideally resize to 224x224)
        # For this demo, we'll assume the model handles the input size or we resize in the loop
        # But ResNet expects 3 channels. Our create_spectrogram_images returns (N, Ch, F, T).
        # We need to map 22 channels to 3. 
        # Strategy: Take mean of groups of channels or just top 3 channels.
        # Simple strategy: Mean of all channels -> 1 channel, repeat 3 times.
        X_processed = np.mean(X_processed, axis=1) # (N, F, T)
        X_processed = np.stack([X_processed]*3, axis=1) # (N, 3, F, T)
        
        # Resize to 224x224 using interpolation (torch)
        X_tensor = torch.FloatTensor(X_processed)
        X_tensor = nn.functional.interpolate(X_tensor, size=(224, 224), mode='bilinear', align_corners=False)
        X_processed = X_tensor.numpy()
        
    else: # custom
        # EEGNet expects (Batch, Chans, Samples)
        X_processed = X
        
    # Convert string labels to numeric (0-3)
    # MOABB returns labels like 'left_hand', 'right_hand', 'feet', 'tongue'
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
    
    # Cross Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc_scores = []
    all_fold_preds = []
    all_fold_labels = []
    fold_results = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_processed, y)):
        print(f"Fold {fold+1}/5")
        
        X_train, X_val = X_processed[train_idx], X_processed[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Init Model
        if model_type == 'transfer':
            model = TransferLearningModel(nb_classes=4).to(device)
        else:
            model = EEGNet(Chans=X.shape[1], Samples=X.shape[2]).to(device)
            
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Early stopping parameters
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        epochs_trained = 0
        
        # Training Loop
        for epoch in range(epochs):
            model.train()
            train_loss = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            # Validation
            model.eval()
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            val_acc = accuracy_score(all_labels, all_preds)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss/len(train_loader):.4f} - Val Acc: {val_acc:.4f}")
            
            # Early stopping check
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                epochs_trained = epoch + 1
                # Save best model for this fold
                torch.save(model.state_dict(), f"model_{model_type}_subj{subject_id}_fold{fold}.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best Val Acc: {best_val_acc:.4f}")
                    break
        
        # Collect predictions from best model for this fold
        model.load_state_dict(torch.load(f"model_{model_type}_subj{subject_id}_fold{fold}.pth"))
        model.eval()
        fold_preds = []
        fold_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                fold_preds.extend(preds.cpu().numpy())
                fold_labels.extend(labels.cpu().numpy())
        
        all_fold_preds.extend(fold_preds)
        all_fold_labels.extend(fold_labels)
        acc_scores.append(best_val_acc)
        fold_results.append({
            'fold': fold + 1,
            'accuracy': float(best_val_acc),
            'epochs_trained': epochs_trained
        })
    
    # Calculate final metrics
    avg_accuracy = np.mean(acc_scores)
    std_accuracy = np.std(acc_scores)
    
    # Confusion Matrix
    cm = confusion_matrix(all_fold_labels, all_fold_preds)
    
    # Classification Report
    class_names = list(label_encoder.classes_)
    report = classification_report(all_fold_labels, all_fold_preds, 
                                   target_names=class_names, 
                                   output_dict=True)
    
    # Training time
    training_time = time.time() - start_time
    
    # Prepare results dictionary
    results = {
        'model_type': model_type,
        'subject_id': subject_id,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'training_time_seconds': float(training_time),
        'training_time_formatted': f"{int(training_time // 60)}m {int(training_time % 60)}s",
        'average_accuracy': float(avg_accuracy),
        'std_accuracy': float(std_accuracy),
        'fold_accuracies': [float(acc) for acc in acc_scores],
        'fold_results': fold_results,
        'confusion_matrix': cm.tolist(),
        'classification_report': {
            'feet': {
                'precision': float(report['feet']['precision']),
                'recall': float(report['feet']['recall']),
                'f1-score': float(report['feet']['f1-score'])
            },
            'left_hand': {
                'precision': float(report['left_hand']['precision']),
                'recall': float(report['left_hand']['recall']),
                'f1-score': float(report['left_hand']['f1-score'])
            },
            'right_hand': {
                'precision': float(report['right_hand']['precision']),
                'recall': float(report['right_hand']['recall']),
                'f1-score': float(report['right_hand']['f1-score'])
            },
            'tongue': {
                'precision': float(report['tongue']['precision']),
                'recall': float(report['tongue']['recall']),
                'f1-score': float(report['tongue']['f1-score'])
            }
        },
        'class_names': class_names
    }
    
    # Save results to JSON
    results_file = f"results_{model_type}_subj{subject_id}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Average Accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Training Time: {int(training_time // 60)}m {int(training_time % 60)}s")
    print(f"Results saved to: {results_file}")
    print(f"{'='*60}\n")
    
    return avg_accuracy

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='custom', choices=['custom', 'transfer'])
    parser.add_argument('--subject', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    
    train_model(args.model, args.subject, args.epochs)
