import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from data_preprocessing import DataPreprocessor
import os
import cv2
from sklearn.model_selection import train_test_split

def load_test_data():
    """Load test data for performance analysis"""
    print("📁 Loading test data...")
    
    processor = DataPreprocessor()
    metadata = processor.load_metadata()
    
    if metadata is None:
        return None, None, None
    
    # Load images from both parts
    folders = [
        '../data/raw/HAM10000_images_part_1',
        '../data/raw/HAM10000_images_part_2'
    ]
    
    images = []
    true_labels = []
    disease_mapping = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
    
    # Use smaller subset for testing (to avoid memory issues)
    test_size = 500
    test_metadata = metadata.sample(n=min(test_size, len(metadata)), random_state=42)
    
    for idx, row in test_metadata.iterrows():
        image_file = f"{row['image_id']}.jpg"
        for folder in folders:
            image_path = os.path.join(folder, image_file)
            if os.path.exists(image_path):
                image = cv2.imread(image_path)
                if image is not None:
                    image = cv2.resize(image, (224, 224))
                    image = image / 255.0
                    images.append(image)
                    true_labels.append(disease_mapping[row['dx']])
                    break
    
    print(f"✅ Loaded {len(images)} test images")
    return np.array(images), np.array(true_labels), disease_mapping

def generate_performance_report():
    """Generate comprehensive performance report with matrices"""
    print("📊 GENERATING PERFORMANCE REPORT")
    print("=" * 60)
    
    # Load model
    model_path = '../models/saved_models/complete_dataset_model.h5'
    if not os.path.exists(model_path):
        print("❌ Model not found! Please train the model first.")
        return
    
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
    
    # Load test data
    X_test, y_true, disease_mapping = load_test_data()
    if X_test is None:
        return
    
    # Get predictions
    print("🧠 Generating predictions...")
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Reverse disease mapping for labels
    reverse_mapping = {v: k for k, v in disease_mapping.items()}
    class_names = [reverse_mapping[i] for i in range(7)]
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    print("\n" + "🎯 PERFORMANCE METRICS" + "="*40)
    print(f"📈 Overall Accuracy: {accuracy:.2%}")
    print(f"📊 Test Samples: {len(X_test)}")
    
    # 1. CONFUSION MATRIX
    print("\n" + "1. CONFUSION MATRIX" + "="*35)
    plot_confusion_matrix(conf_matrix, class_names)
    
    # 2. CLASSIFICATION REPORT
    print("\n" + "2. CLASSIFICATION REPORT" + "="*32)
    print_classification_report(y_true, y_pred, class_names)
    
    # 3. CONFIDENCE ANALYSIS
    print("\n" + "3. CONFIDENCE ANALYSIS" + "="*33)
    plot_confidence_analysis(y_pred_proba)
    
    # 4. CLASS-WISE ACCURACY
    print("\n" + "4. CLASS-WISE PERFORMANCE" + "="*30)
    plot_class_accuracy(conf_matrix, class_names)
    
    # 5. MODEL ARCHITECTURE SUMMARY
    print("\n" + "5. MODEL SUMMARY" + "="*40)
    print_model_summary(model)
    
    print("\n" + "="*60)
    print("🎉 PERFORMANCE ANALYSIS COMPLETE!")

def plot_confusion_matrix(conf_matrix, class_names):
    """Plot and display confusion matrix"""
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Confusion Matrix - Skin Disease Classification', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Labels', fontsize=12)
    plt.ylabel('True Labels', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('../reports/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print numerical matrix
    print("Confusion Matrix (Numerical):")
    print("Rows: True Labels, Columns: Predicted Labels")
    print()
    
    # Header
    print("      " + "  ".join(f"{name:>6}" for name in class_names))
    # Rows
    for i, row in enumerate(conf_matrix):
        print(f"{class_names[i]:>6} " + "  ".join(f"{val:6}" for val in row))
    
    # Calculate metrics from confusion matrix
    accuracy_per_class = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    print("\nClass-wise Accuracy:")
    for i, acc in enumerate(accuracy_per_class):
        print(f"  {class_names[i]}: {acc:.1%}")

def print_classification_report(y_true, y_pred, class_names):
    """Print detailed classification report"""
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=False)
    print(report)
    
    # Additional metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    print("\nOverall Metrics (Weighted):")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1-Score:  {f1:.3f}")

def plot_confidence_analysis(y_pred_proba):
    """Analyze and plot prediction confidence"""
    confidence_scores = np.max(y_pred_proba, axis=1)
    
    plt.figure(figsize=(12, 4))
    
    # Plot 1: Confidence distribution
    plt.subplot(1, 2, 1)
    plt.hist(confidence_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(x=0.7, color='red', linestyle='--', label='70% Confidence Target')
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prediction Confidence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Confidence thresholds
    plt.subplot(1, 2, 2)
    thresholds = np.arange(0.1, 1.0, 0.1)
    percentages = [(confidence_scores >= t).mean() for t in thresholds]
    
    plt.plot(thresholds, percentages, marker='o', linewidth=2, markersize=6)
    plt.xlabel('Confidence Threshold')
    plt.ylabel('% of Predictions Above Threshold')
    plt.title('Confidence Threshold Analysis')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/confidence_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print confidence statistics
    print("\nConfidence Statistics:")
    print(f"  Average Confidence: {np.mean(confidence_scores):.1%}")
    print(f"  Confidence Std: {np.std(confidence_scores):.3f}")
    print(f"  Predictions > 70% confidence: {(confidence_scores >= 0.7).mean():.1%}")
    print(f"  Predictions > 80% confidence: {(confidence_scores >= 0.8).mean():.1%}")
    print(f"  Predictions > 90% confidence: {(confidence_scores >= 0.9).mean():.1%}")

def plot_class_accuracy(conf_matrix, class_names):
    """Plot class-wise accuracy"""
    class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))
    
    bars = plt.bar(class_names, class_accuracy, color=colors, edgecolor='black', alpha=0.7)
    plt.axhline(y=0.7, color='red', linestyle='--', label='70% Accuracy Target')
    
    # Add value labels on bars
    for bar, acc in zip(bars, class_accuracy):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.1%}', ha='center', va='bottom', fontweight='bold')
    
    plt.xlabel('Disease Classes')
    plt.ylabel('Accuracy')
    plt.title('Class-wise Classification Accuracy', fontsize=14, fontweight='bold')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim(0, 1.0)
    
    plt.tight_layout()
    plt.savefig('../reports/class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print class-wise performance
    print("\nClass-wise Performance:")
    for i, (class_name, acc) in enumerate(zip(class_names, class_accuracy)):
        status = "✅" if acc >= 0.7 else "⚠️ "
        print(f"  {status} {class_name}: {acc:.1%}")

def print_model_summary(model):
    """Print model architecture summary"""
    print(f"🧠 Model: Complete Dataset Model")
    print(f"📊 Total Parameters: {model.count_params():,}")
    print(f"🏗️  Layers: {len(model.layers)}")
    print(f"📈 Input Shape: {model.input_shape}")
    print(f"🎯 Output Shape: {model.output_shape}")
    
    # Layer summary
    print("\nLayer Architecture:")
    print("-" * 50)
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'output_shape'):
            print(f"Layer {i+1:2d}: {layer.name:20} → {str(layer.output_shape):30}")

def create_reports_directory():
    """Create directory for saving reports"""
    os.makedirs('../reports', exist_ok=True)

def quick_performance_summary():
    """Quick performance summary without plots"""
    print("⚡ QUICK PERFORMANCE SUMMARY")
    print("=" * 50)
    
    model = tf.keras.models.load_model('../models/saved_models/complete_dataset_model.h5')
    X_test, y_true, disease_mapping = load_test_data()
    
    if X_test is not None:
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        accuracy = accuracy_score(y_true, y_pred)
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        print(f"📈 Overall Accuracy: {accuracy:.2%}")
        print(f"🧪 Test Samples: {len(X_test)}")
        
        # Quick confusion matrix
        reverse_mapping = {v: k for k, v in disease_mapping.items()}
        class_names = [reverse_mapping[i] for i in range(7)]
        
        print("\nConfusion Matrix Summary:")
        print(" " * 8 + " ".join(f"{name:>6}" for name in class_names))
        for i, row in enumerate(conf_matrix):
            print(f"{class_names[i]:>6} " + " ".join(f"{val:6}" for val in row))
        
        # Confidence stats
        confidence_scores = np.max(y_pred_proba, axis=1)
        print(f"\n🎯 Confidence: Avg {np.mean(confidence_scores):.1%}, >70%: {(confidence_scores >= 0.7).mean():.1%}")

if __name__ == "__main__":
    create_reports_directory()
    
    # Run comprehensive analysis
    generate_performance_report()
    
    print("\n" + "🎪 ADDITIONAL OPTIONS:")
    print("Run 'python performance_analysis.py --quick' for quick summary")
    print("Run 'python performance_analysis.py --full' for detailed analysis")