import tensorflow as tf
import cv2
import numpy as np
import os

def predict_with_complete_model(image_path):
    """Use the complete dataset model for BEST accuracy"""
    print("🎯 COMPLETE DATASET SKIN DISEASE CLASSIFIER")
    print("=" * 50)
    
    # Try complete model first, fall back to others
    model_paths = [
        '../models/saved_models/complete_dataset_model.h5',
        '../models/saved_models/simple_skin_model.h5'
    ]
    
    model = None
    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                model = tf.keras.models.load_model(model_path)
                model_name = os.path.basename(model_path)
                print(f"✅ Loaded: {model_name}")
                if "complete" in model_name:
                    print("   🚀 Using COMPLETE dataset model (BEST accuracy)")
                else:
                    print("   ⚠️ Using basic model (download part 2 for better accuracy)")
                break
            except:
                continue
    
    if model is None:
        print("❌ No trained model found! Please train a model first.")
        return
    
    # Disease information
    diseases = {
        'akiec': '🔴 Actinic Keratoses (Pre-cancerous sun spots)',
        'bcc': '🟠 Basal Cell Carcinoma (Skin cancer)', 
        'bkl': '🟡 Benign Keratosis (Harmless age spots/warts)',
        'df': '🟢 Dermatofibroma (Harmless hard bump)',
        'mel': '🔵 Melanoma (Dangerous skin cancer)',
        'nv': '🟣 Melanocytic Nevi (Normal moles)',
        'vasc': '🟤 Vascular Lesions (Blood vessel growths)'
    }
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    try:
        print(f"📷 Analyzing: {os.path.basename(image_path)}")
        
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            print("❌ Could not read the image!")
            return
        
        # Enhanced preprocessing
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:,:,0])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        image_display = image.copy()
        image = cv2.resize(image, (224, 224))
        image = image / 255.0
        image = np.expand_dims(image, axis=0)
        
        print("🧠 AI is analyzing with complete dataset model...")
        
        # Get predictions
        predictions = model.predict(image, verbose=0)[0]
        
        # Display results
        print("\n" + "🎯 COMPLETE DATASET RESULTS " + "="*25)
        
        # Show top 3 predictions
        sorted_indices = np.argsort(predictions)[::-1]
        disease_codes = list(diseases.keys())
        
        for i, idx in enumerate(sorted_indices[:3]):
            disease_code = disease_codes[idx]
            disease_name = diseases[disease_code]
            confidence = predictions[idx]
            
            if i == 0:
                print(f"🏥 TOP PREDICTION: {disease_name}")
                print(f"📊 CONFIDENCE: {confidence:.1%}")
                
                # Confidence analysis
                if confidence > 0.8:
                    print("   ✅ EXCELLENT confidence")
                elif confidence > 0.6:
                    print("   👍 GOOD confidence") 
                elif confidence > 0.4:
                    print("   ⚠️  MODERATE confidence")
                else:
                    print("   🔍 LOW confidence - try a clearer image")
            else:
                print(f"   #{i+1}: {disease_name} - {confidence:.1%}")
        
        print("\n⚠️  MEDICAL DISCLAIMER " + "="*30)
        print("   STUDENT PROJECT - Not for medical diagnosis!")
        print("   Always consult a healthcare professional!")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    print("🎪 COMPLETE DATASET SKIN CLASSIFIER")
    print("Now with 10,015 training images!")
    print()
    
    image_path = input("📁 Enter the path to your skin image: ").strip()
    image_path = image_path.strip('"').strip("'")
    
    predict_with_complete_model(image_path)
    
    print()
    again = input("🔄 Analyze another image? (y/n): ").lower()
    if again == 'y':
        main()

if __name__ == "__main__":
    main()