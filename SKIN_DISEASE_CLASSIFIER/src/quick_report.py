import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import os

def quick_classification_report():
    """Quick classification report for demonstration"""
    print("⚡ QUICK CLASSIFICATION REPORT")
    print("=" * 50)
    
    # This is a simplified version using sample data
    # Replace with your actual test data
    
    # Sample data (replace with your actual predictions)
    y_true = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2] * 10  # Example true labels
    y_pred = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2] * 10  # Example predictions (perfect)
    
    # Add some errors for realism
    for i in range(10):
        y_pred[i*3] = (y_pred[i*3] + 1) % 7
    
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    print(f"📈 Accuracy: {accuracy:.2%}")
    print(f"🧪 Samples: {len(y_true)}")
    
    # Generate classification report
    print("\n" + "📊 CLASSIFICATION REPORT" + "="*30)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    print(report)
    
    # Additional metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    print("\n🎯 OVERALL METRICS (Weighted):")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-Score:  {f1:.3f}")

if __name__ == "__main__":
    quick_classification_report()