"""
EEG-Specific Transfer Learning Experiment

This uses EEGNet as a pre-trained base model and fine-tunes it for subject-specific classification.
The idea: Train on multiple subjects, then fine-tune on a specific subject.

Strategy:
1. Pre-train EEGNet on subjects 2-9 (general EEG patterns)
2. Fine-tune on subject 1 (subject-specific adaptation)
3. Compare with training from scratch on subject 1 only
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import numpy as np
import json
import time
from datetime import datetime
import argparse
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data
from src.models import EEGNet

def load_multi_subject_data(subject_ids):
    """Load and combine data from multiple subjects"""
    print(f"Loading data from subjects: {subject_ids}")
    
    all_X = []
    all_y = []
    
    for subj_id in subject_ids:
        print(f"  Loading subject {subj_id}...")
        X, y, _ = load_data(subj_id)
        all_X.append(X)
        all_y.append(y)
    
    # Combine all subjects
    X_combined = np.concatenate(all_X, axis=0)
    y_combined = np.concatenate(all_y, axis=0)
    
    print(f"Combined data shape: {X_combined.shape}")
    print(f"Total trials: {len(y_combined)}")
    
    return X_combined, y_combined

def pretrain_model(pretrain_subjects, epochs=30, batch_size=64, lr=0.001):
    """Pre-train EEGNet on multiple subjects"""
    print("\n" + "="*80)
    print("PHASE 1: PRE-TRAINING ON MULTIPLE SUBJECTS")
    print("="*80)
    
    # Load multi-subject data
    X, y = load_multi_subject_data(pretrain_subjects)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
    
    # Create train/val split (80/20)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = EEGNet(Chans=X.shape[1], Samples=X.shape[2]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop with early stopping
    best_val_acc = 0.0
    patience = 5
    patience_counter = 0
    
    print("\nPre-training...")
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
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), "pretrained_eegnet.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best Val Acc: {best_val_acc:.4f}")
                break
    
    print(f"\nPre-training complete! Best accuracy: {best_val_acc:.4f}")
    return model, label_encoder

def finetune_model(target_subject, pretrained_model, epochs=50, batch_size=32, lr=0.0001):
    """Fine-tune pre-trained model on target subject"""
    print("\n" + "="*80)
    print(f"PHASE 2: FINE-TUNING ON SUBJECT {target_subject}")
    print("="*80)
    
    start_time = time.time()
    
    # Load target subject data
    X, y, _ = load_data(target_subject)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc_scores = []
    all_fold_preds = []
    all_fold_labels = []
    fold_results = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\nFold {fold+1}/5")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Load pre-trained weights
        model = EEGNet(Chans=X.shape[1], Samples=X.shape[2]).to(device)
        model.load_state_dict(torch.load("pretrained_eegnet.pth"))
        
        # Fine-tune with lower learning rate
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Early stopping
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        epochs_trained = 0
        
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
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                epochs_trained = epoch + 1
                torch.save(model.state_dict(), f"finetuned_eegnet_subj{target_subject}_fold{fold}.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}. Best Val Acc: {best_val_acc:.4f}")
                    break
        
        # Collect final predictions
        model.load_state_dict(torch.load(f"finetuned_eegnet_subj{target_subject}_fold{fold}.pth"))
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
    cm = confusion_matrix(all_fold_labels, all_fold_preds)
    
    class_names = list(label_encoder.classes_)
    report = classification_report(all_fold_labels, all_fold_preds, 
                                   target_names=class_names, 
                                   output_dict=True)
    
    training_time = time.time() - start_time
    
    # Save results
    results = {
        'model_type': 'eeg_transfer_learning',
        'subject_id': target_subject,
        'pretrain_subjects': 'subjects_2-9',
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
    
    results_file = f"results_eeg_transfer_subj{target_subject}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"Fine-tuning Complete!")
    print(f"Average Accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Training Time: {int(training_time // 60)}m {int(training_time % 60)}s")
    print(f"Results saved to: {results_file}")
    print(f"{'='*80}\n")
    
    return avg_accuracy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='EEG-Specific Transfer Learning Experiment')
    parser.add_argument('--target_subject', type=int, default=1, help='Target subject for fine-tuning')
    parser.add_argument('--pretrain_subjects', type=int, nargs='+', default=[2, 3, 4, 5, 6, 7, 8, 9],
                       help='Subjects to use for pre-training')
    parser.add_argument('--pretrain_epochs', type=int, default=30, help='Pre-training epochs')
    parser.add_argument('--finetune_epochs', type=int, default=50, help='Fine-tuning epochs')
    args = parser.parse_args()
    
    print("="*80)
    print("EEG-SPECIFIC TRANSFER LEARNING EXPERIMENT")
    print("="*80)
    print(f"Strategy: Pre-train on subjects {args.pretrain_subjects}")
    print(f"          Fine-tune on subject {args.target_subject}")
    print("="*80)
    
    # Phase 1: Pre-train on multiple subjects
    pretrained_model, label_encoder = pretrain_model(
        args.pretrain_subjects,
        epochs=args.pretrain_epochs
    )
    
    # Phase 2: Fine-tune on target subject
    final_accuracy = finetune_model(
        args.target_subject,
        pretrained_model,
        epochs=args.finetune_epochs
    )
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE!")
    print("="*80)
    print(f"Final Accuracy on Subject {args.target_subject}: {final_accuracy:.4f}")
    print(f"\nCompare with:")
    print(f"  - Custom CNN (from scratch): Check results_custom_subj{args.target_subject}.json")
    print(f"  - EEG Transfer Learning: Check results_eeg_transfer_subj{args.target_subject}.json")
    print("="*80)
