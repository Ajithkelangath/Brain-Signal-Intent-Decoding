"""
Train Both Models Script
Trains both CNN (EEGNet) and Transfer Learning (ResNet50) models sequentially
with early stopping and saves comprehensive comparison metrics.
"""
import argparse
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.train import train_model

def main():
    parser = argparse.ArgumentParser(description='Train both CNN and Transfer Learning models')
    parser.add_argument('--subject', type=int, default=1, help='Subject ID (1-9)')
    parser.add_argument('--epochs', type=int, default=50, help='Maximum epochs (early stopping will apply)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    args = parser.parse_args()
    
    print("="*80)
    print("BRAIN SIGNAL INTENT DECODING - MODEL COMPARISON TRAINING")
    print("="*80)
    print(f"Subject: {args.subject}")
    print(f"Max Epochs: {args.epochs} (with early stopping)")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print("="*80)
    
    # Train Custom CNN (EEGNet)
    print("\n" + "="*80)
    print("TRAINING MODEL 1: Custom CNN (EEGNet)")
    print("="*80 + "\n")
    
    cnn_accuracy = train_model(
        model_type='custom',
        subject_id=args.subject,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
    
    # Train Transfer Learning (ResNet50)
    print("\n" + "="*80)
    print("TRAINING MODEL 2: Transfer Learning (ResNet50)")
    print("="*80 + "\n")
    
    transfer_accuracy = train_model(
        model_type='transfer',
        subject_id=args.subject,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
    
    # Final Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - FINAL SUMMARY")
    print("="*80)
    print(f"Custom CNN (EEGNet) Accuracy:        {cnn_accuracy:.4f}")
    print(f"Transfer Learning (ResNet50) Accuracy: {transfer_accuracy:.4f}")
    print(f"\nBest Model: {'Custom CNN' if cnn_accuracy > transfer_accuracy else 'Transfer Learning'}")
    print(f"Improvement: {abs(cnn_accuracy - transfer_accuracy):.4f}")
    print("\nResults saved to:")
    print(f"  - results_custom_subj{args.subject}.json")
    print(f"  - results_transfer_subj{args.subject}.json")
    print("\nRun 'streamlit run app.py' to view detailed comparison!")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
