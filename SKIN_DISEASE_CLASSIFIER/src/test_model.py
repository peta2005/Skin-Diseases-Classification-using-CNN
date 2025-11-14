import tensorflow as tf
import numpy as np
import cv2
import os

def test_trained_model():
    print("🧪 TESTING TRAINED MODEL")
    print("=" * 40)
    
    # Load the trained model
    model_path = '../models/saved_models/simple_skin_model.h5'
    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        return
    
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
    
    # Disease classes
    classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    class_names = {
        'akiec': 'Actinic keratoses',
        'bcc': 'Basal cell carcinoma', 
        'bkl': 'Benign keratosis',
        'df': 'Dermatofibroma',
        'mel': 'Melanoma',
        'nv': 'Melanocytic nevi',
        'vasc': 'Vascular lesions'
    }
    
    # Test on a few random images
    image_folder = '../data/raw/HAM10000_images_part_1'
    image_files = [f for f in os.listdir(image_folder) if f.endswith('.jpg')][:5]  # Test 5 images
    
    print(f"\n🔍 Testing on {len(image_files)} images:")
    
    for image_file in image_files:
        # Load and preprocess image
        image_path = os.path.join(image_folder, image_file)
        image = cv2.imread(image_path)
        image = cv2.resize(image, (224, 224))
        image = image / 255.0
        image = np.expand_dims(image, axis=0)  # Add batch dimension
        
        # Predict
        predictions = model.predict(image, verbose=0)
        predicted_class = classes[np.argmax(predictions)]
        confidence = np.max(predictions)
        
        print(f"📷 {image_file}:")
        print(f"   🩺 Prediction: {class_names[predicted_class]}")
        print(f"   📊 Confidence: {confidence:.2%}")
        print()

if __name__ == "__main__":
    test_trained_model()