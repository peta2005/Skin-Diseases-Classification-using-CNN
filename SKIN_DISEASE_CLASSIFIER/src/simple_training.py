import tensorflow as tf
from model import SkinDiseaseModel
from data_preprocessing import DataPreprocessor
from train import ModelTrainer
import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

def load_images_manually(metadata, image_folder):
    """Reliable manual image loading"""
    print("🖼️ Manually loading images...")
    
    images = []
    labels = []
    
    # Disease mapping
    disease_mapping = {
        'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 
        'mel': 4, 'nv': 5, 'vasc': 6
    }
    
    available_files = set(os.listdir(image_folder))
    
    for idx, row in metadata.iterrows():
        image_id = row['image_id']
        image_file = f"{image_id}.jpg"
        
        if image_file in available_files:
            # Load image
            image_path = os.path.join(image_folder, image_file)
            image = cv2.imread(image_path)
            
            if image is not None:
                # Resize and normalize
                image = cv2.resize(image, (224, 224))
                image = image / 255.0
                
                images.append(image)
                labels.append(disease_mapping[row['dx']])
        
        # Progress
        if idx % 1000 == 0:
            print(f"Loaded {len(images)}/{idx} images...")
    
    print(f"✅ Successfully loaded {len(images)} images")
    return np.array(images), np.array(labels)

def main():
    print("🚀 ENHANCED SIMPLE TRAINING - BETTER ACCURACY")
    print("=" * 50)
    
    try:
        # 1. Load metadata
        print("📁 Loading metadata...")
        processor = DataPreprocessor()
        metadata = processor.load_metadata()
        
        if metadata is None:
            print("❌ Failed to load metadata")
            return
        
        # 2. Manually load images (RELIABLE METHOD)
        image_folder = '../data/raw/HAM10000_images_part_1'
        images, labels = load_images_manually(metadata, image_folder)
        
        if len(images) == 0:
            print("❌ No images loaded!")
            return
        
        # 3. Convert labels to categorical
        labels_categorical = tf.keras.utils.to_categorical(labels, num_classes=7)
        
        # 4. Split data
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels_categorical, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"✅ Training set: {X_train.shape[0]} images")
        print(f"✅ Validation set: {X_val.shape[0]} images")
        
        # 5. Create IMPROVED model
        print("🧠 Creating IMPROVED model...")
        
        # Enhanced model architecture
        model = tf.keras.Sequential([
            # First conv block
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Second conv block  
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Third conv block
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Fourth conv block - EXTRA LAYER FOR BETTER ACCURACY
            tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Dense layers
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(256, activation='relu'),  # EXTRA DENSE LAYER
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(7, activation='softmax')
        ])
        
        # Better optimizer with lower learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ Model created with {model.count_params():,} parameters")
        
        # 6. Train for MORE epochs with callbacks
        print("🏃 Starting ENHANCED training (20 epochs)...")
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(
                '../models/saved_models/enhanced_skin_model.h5',
                save_best_only=True,
                monitor='val_accuracy'
            )
        ]
        
        history = model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=20,  # MORE EPOCHS FOR BETTER ACCURACY
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # 7. Save the model
        model.save('../models/saved_models/enhanced_skin_model.h5')
        print("💾 Enhanced model saved successfully!")
        
        # 8. Show results
        print("\n🎉 ENHANCED TRAINING COMPLETE!")
        final_val_accuracy = history.history['val_accuracy'][-1]
        final_train_accuracy = history.history['accuracy'][-1]
        
        print(f"📊 Final Training Accuracy: {final_train_accuracy:.2%}")
        print(f"📊 Final Validation Accuracy: {final_val_accuracy:.2%}")
        
        # Show improvement if we have previous model
        try:
            old_model = tf.keras.models.load_model('../models/saved_models/simple_skin_model.h5')
            old_loss, old_accuracy = old_model.evaluate(X_val, y_val, verbose=0)
            improvement = final_val_accuracy - old_accuracy
            print(f"📈 Accuracy Improvement: +{improvement:.2%}")
        except:
            print("📈 This is a new enhanced model!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()