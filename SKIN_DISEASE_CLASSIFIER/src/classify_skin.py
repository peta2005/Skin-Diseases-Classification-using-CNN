import tensorflow as tf
import cv2
import numpy as np
import os

def classify_skin_disease(image_path):
    """
    SIMPLE SKIN DISEASE CLASSIFIER
    Just give it any skin image and it will predict the disease!
    """
    print("🩺 SKIN DISEASE CLASSIFIER")
    print("=" * 50)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("💡 Make sure the path is correct!")
        return
    
    # Load the trained model
    try:
        model = tf.keras.models.load_model('../models/saved_models/simple_skin_model.h5')
        print("✅ AI Model loaded successfully!")
    except:
        print("❌ Model not found! Please train the model first.")
        print("💡 Run: python simple_training.py")
        return
    
    # Disease information - SIMPLE EXPLANATIONS
    diseases = {
        'akiec': '🔴 Actinic Keratoses - Sun-induced pre-cancerous spots',
        'bcc': '🟠 Basal Cell Carcinoma - Most common skin cancer', 
        'bkl': '🟡 Benign Keratosis - Harmless age spots/warts',
        'df': '🟢 Dermatofibroma - Harmless hard bump',
        'mel': '🔵 Melanoma - Dangerous skin cancer',
        'nv': '🟣 Melanocytic Nevi - Normal moles',
        'vasc': '🟤 Vascular Lesions - Blood vessel growths'
    }
    
    # Load and process the image
    try:
        print(f"📷 Analyzing: {os.path.basename(image_path)}")
        image = cv2.imread(image_path)
        
        if image is None:
            print("❌ Could not read the image!")
            print("💡 Make sure it's a valid image file (jpg, png, etc.)")
            return
        
        # Resize to what the model expects
        image_display = image.copy()
        image = cv2.resize(image, (224, 224))
        image = image / 255.0  # Normalize
        image = np.expand_dims(image, axis=0)  # Add batch dimension
        
        print("🧠 AI is analyzing the image...")
        
        # Get predictions
        predictions = model.predict(image, verbose=0)[0]
        
        # Find the top prediction
        best_pred_idx = np.argmax(predictions)
        disease_codes = list(diseases.keys())
        best_disease = disease_codes[best_pred_idx]
        confidence = predictions[best_pred_idx]
        
        # Display results
        print("\n" + "🎯 RESULTS " + "="*40)
        print(f"🏥 PREDICTION: {diseases[best_disease]}")
        print(f"📊 CONFIDENCE: {confidence:.1%}")
        
        # Show other possible diseases
        print(f"\n🔍 OTHER POSSIBILITIES:")
        sorted_indices = np.argsort(predictions)[::-1]  # Sort high to low
        
        for i, idx in enumerate(sorted_indices[1:4]):  # Show next 3
            disease = disease_codes[idx]
            conf = predictions[idx]
            print(f"   {i+2}. {diseases[disease]} - {conf:.1%}")
        
        # Important disclaimer
        print("\n⚠️  MEDICAL DISCLAIMER " + "="*30)
        print("   This is a STUDENT PROJECT for demonstration only!")
        print("   NOT for real medical diagnosis!")
        print("   Always consult a REAL DOCTOR for skin concerns!")
        print("=" * 50)
        
        # Try to show the image
        try:
            cv2.imshow('Skin Image Being Analyzed', cv2.resize(image_display, (500, 500)))
            print("\n🖼️ Image displayed. Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            print("ℹ️  Image preview not available in this environment")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure the image file is not corrupted")

def main():
    """
    MAIN FUNCTION - JUST GIVE IT AN IMAGE PATH!
    """
    print("🎪 WELCOME TO SKIN DISEASE CLASSIFIER!")
    print("Just give me any skin image and I'll analyze it!")
    print()
    
    # Ask for image path
    image_path = input("📁 Enter the path to your skin image: ").strip()
    
    # Remove quotes if user copy-pastes with quotes
    image_path = image_path.strip('"').strip("'")
    
    # Classify the image
    classify_skin_disease(image_path)
    
    # Ask if user wants to try another image
    print()
    again = input("🔄 Analyze another image? (y/n): ").lower()
    if again == 'y':
        main()

if __name__ == "__main__":
    main()