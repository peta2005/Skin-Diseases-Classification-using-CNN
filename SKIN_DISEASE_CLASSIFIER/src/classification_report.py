import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from data_preprocessing import DataPreprocessor
import os
import cv2
from sklearn.model_selection import train_test_split

def generate_classification_report():
    """Generate detailed classification report with all metrics"""
    print("📊 CLASSIFICATION REPORT")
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
    
    # Class names
    reverse_mapping = {v: k for k, v in disease_mapping.items()}
    class_names = [reverse_mapping[i] for i in range(7)]
    class_names_display = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    
    # Calculate overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    print(f"\n🎯 OVERALL PERFORMANCE")
    print("-" * 40)
    print(f"📈 Accuracy: {accuracy:.2%}")
    print(f"🧪 Test Samples: {len(X_test)}")
    print(f"🎯 Classes: {len(class_names)}")
    
    # 1. DETAILED CLASSIFICATION REPORT
    print(f"\n{'='*60}")
    print("1. DETAILED CLASSIFICATION REPORT")
    print(f"{'='*60}")
    
    report = classification_report(y_true, y_pred, target_names=class_names_display, digits=3)
    print(report)
    
    # 2. METRICS TABLE
    print(f"\n{'='*60}")
    print("2. METRICS TABLE")
    print(f"{'='*60}")
    print_metrics_table(y_true, y_pred, class_names_display)
    
    # 3. CONFIDENCE ANALYSIS
    print(f"\n{'='*60}")
    print("3. CONFIDENCE ANALYSIS")
    print(f"{'='*60}")
    confidence_analysis(y_pred_proba)
    
    # 4. CLASS DISTRIBUTION
    print(f"\n{'='*60}")
    print("4. CLASS DISTRIBUTION")
    print(f"{'='*60}")
    class_distribution_analysis(y_true, class_names_display)
    
    # 5. PERFORMANCE SUMMARY
    print(f"\n{'='*60}")
    print("5. PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    performance_summary(y_true, y_pred, y_pred_proba)

def load_test_data():
    """Load test data for classification report"""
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
    
    # Use smaller subset for testing
    test_size = 800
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

def print_metrics_table(y_true, y_pred, class_names):
    """Print formatted metrics table"""
    from sklearn.metrics import precision_recall_fscore_support
    
    # Calculate metrics for each class
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    # Calculate accuracy for each class
    conf_matrix = confusion_matrix(y_true, y_pred)
    class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    
    print("\n" + "Class-wise Performance Metrics:")
    print("-" * 85)
    print(f"{'Class':<8} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Accuracy':<10} {'Support':<10}")
    print("-" * 85)
    
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<8} {precision[i]:<10.3f} {recall[i]:<10.3f} {f1[i]:<10.3f} {class_accuracy[i]:<10.3f} {support[i]:<10}")
    
    # Overall weighted averages
    precision_avg, recall_avg, f1_avg, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    accuracy_avg = accuracy_score(y_true, y_pred)
    
    print("-" * 85)
    print(f"{'WEIGHTED':<8} {precision_avg:<10.3f} {recall_avg:<10.3f} {f1_avg:<10.3f} {accuracy_avg:<10.3f} {len(y_true):<10}")
    
    # Macro averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
    print(f"{'MACRO':<8} {precision_macro:<10.3f} {recall_macro:<10.3f} {f1_macro:<10.3f} {'-':<10} {'-':<10}")

def confidence_analysis(y_pred_proba):
    """Analyze prediction confidence"""
    confidence_scores = np.max(y_pred_proba, axis=1)
    
    print("\nConfidence Statistics:")
    print("-" * 40)
    print(f"Average Confidence: {np.mean(confidence_scores):.3f}")
    print(f"Median Confidence:  {np.median(confidence_scores):.3f}")
    print(f"Std Deviation:      {np.std(confidence_scores):.3f}")
    print(f"Min Confidence:     {np.min(confidence_scores):.3f}")
    print(f"Max Confidence:     {np.max(confidence_scores):.3f}")
    
    print(f"\nConfidence Distribution:")
    print("-" * 40)
    thresholds = [0.3, 0.5, 0.7, 0.8, 0.9]
    for threshold in thresholds:
        percentage = (confidence_scores >= threshold).mean() * 100
        print(f"≥ {threshold}: {percentage:5.1f}% of predictions")
    
    # High confidence analysis
    high_confidence = confidence_scores >= 0.7
    print(f"\nHigh Confidence Analysis (≥70%):")
    print(f"High confidence predictions: {high_confidence.sum()}/{len(confidence_scores)} ({high_confidence.mean():.1%})")

def class_distribution_analysis(y_true, class_names):
    """Analyze class distribution in test set"""
    from collections import Counter
    
    class_counts = Counter(y_true)
    total_samples = len(y_true)
    
    print("\nClass Distribution in Test Set:")
    print("-" * 45)
    print(f"{'Class':<8} {'Count':<8} {'Percentage':<12}")
    print("-" * 45)
    
    for class_idx, count in sorted(class_counts.items()):
        class_name = class_names[class_idx]
        percentage = (count / total_samples) * 100
        print(f"{class_name:<8} {count:<8} {percentage:<12.1f}%")
    
    print(f"{'Total':<8} {total_samples:<8} {100:<12.1f}%")

def performance_summary(y_true, y_pred, y_pred_proba):
    """Generate performance summary"""
    from sklearn.metrics import precision_recall_fscore_support
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    confidence_scores = np.max(y_pred_proba, axis=1)
    avg_confidence = np.mean(confidence_scores)
    
    print("\n📋 PERFORMANCE SUMMARY")
    print("-" * 35)
    print(f"🎯 Overall Accuracy:    {accuracy:.2%}")
    print(f"📊 Weighted Precision:  {precision:.3f}")
    print(f"📊 Weighted Recall:     {recall:.3f}")
    print(f"📊 Weighted F1-Score:   {f1:.3f}")
    print(f"💪 Average Confidence:  {avg_confidence:.2%}")
    print(f"🧪 Test Samples:       {len(y_true)}")
    print(f"🎯 Classes:            {len(np.unique(y_true))}")
    
    # Performance rating
    if accuracy >= 0.8:
        rating = "EXCELLENT 🏆"
    elif accuracy >= 0.7:
        rating = "VERY GOOD 🎯"
    elif accuracy >= 0.6:
        rating = "GOOD 👍"
    else:
        rating = "NEEDS IMPROVEMENT ⚠️"
    
    print(f"📈 Performance Rating:  {rating}")

def save_report_to_file():
    """Save classification report to text file"""
    import sys
    from io import StringIO
    
    # Redirect stdout to capture the report
    old_stdout = sys.stdout
    sys.stdout = captured_output = StringIO()
    
    # Generate report
    generate_classification_report()
    
    # Reset stdout
    sys.stdout = old_stdout
    
    # Save to file
    report_content = captured_output.getvalue()
    os.makedirs('../reports', exist_ok=True)
    
    with open('../reports/classification_report.txt', 'w', encoding='utf-8') as f:
        f.write("SKIN DISEASE CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(report_content)
    
    print("💾 Report saved to: ../reports/classification_report.txt")

if __name__ == "__main__":
    print("Generating Classification Report...")
    generate_classification_report()
    
    # Ask to save report
    save = input("\n💾 Save this report to file? (y/n): ").lower()
    if save == 'y':
        save_report_to_file()
        print("✅ Report saved successfully!")