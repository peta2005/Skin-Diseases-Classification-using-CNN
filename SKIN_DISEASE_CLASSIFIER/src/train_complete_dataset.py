import tensorflow as tf
from data_preprocessing import DataPreprocessor
import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

def load_all_images(metadata):
    """Load images from BOTH part1 and part2 folders"""
    print("🖼️ Loading images from COMPLETE dataset...")
    
    images = []
    labels = []
    
    # Disease mapping
    disease_mapping = {
        'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 
        'mel': 4, 'nv': 5, 'vasc': 6
    }
    
    # Check both folders
    folders = [
        '../data/raw/HAM10000_images_part_1',
        '../data/raw/HAM10000_images_part_2'
    ]
    
    loaded_count = 0
    missing_count = 0
    
    for idx, row in metadata.iterrows():
        image_id = row['image_id']
        image_file = f"{image_id}.jpg"
        image_found = False
        
        # Search in both folders
        for folder in folders:
            image_path = os.path.join(folder, image_file)
            if os.path.exists(image_path):
                image = cv2.imread(image_path)
                if image is not None:
                    # Resize and normalize
                    image = cv2.resize(image, (224, 224))
                    image = image / 255.0
                    
                    images.append(image)
                    labels.append(disease_mapping[row['dx']])
                    loaded_count += 1
                    image_found = True
                    break
        
        if not image_found:
            missing_count += 1
        
        # Progress indicator
        if idx % 1000 == 0:
            print(f"Processed {idx}/{len(metadata)} images...")
    
    print(f"✅ Successfully loaded {loaded_count} images")
    print(f"❌ Missing {missing_count} images")
    
    return np.array(images), np.array(labels)

def create_complete_model():
    """Train model with COMPLETE dataset (10,015 images)"""
    print("🚀 TRAINING WITH COMPLETE DATASET")
    print("=" * 50)
    
    # 1. Load metadata
    processor = DataPreprocessor()
    metadata = processor.load_metadata()
    
    if metadata is None:
        print("❌ Failed to load metadata")
        return
    
    print(f"📊 Dataset info: {len(metadata)} total images in metadata")
    
    # 2. Load ALL images from both parts
    images, labels = load_all_images(metadata)
    
    if len(images) == 0:
        print("❌ No images loaded!")
        return
    
    print(f"🎯 Training with {len(images)} actual images")
    
    # 3. Convert labels
    labels_categorical = tf.keras.utils.to_categorical(labels, num_classes=7)
    
    # 4. Split data (80% train, 20% validation)
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels_categorical, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"✅ Training set: {X_train.shape[0]} images")
    print(f"✅ Validation set: {X_val.shape[0]} images")
    
    # 5. Create IMPROVED model
    print("🧠 Creating enhanced model...")
    
    model = tf.keras.Sequential([
        # Conv block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Conv block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Conv block 3
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Conv block 4
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(7, activation='softmax')
    ])
    
    # Compile with better optimizer
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✅ Model created with {model.count_params():,} parameters")
    
    # 6. Train with callbacks
    print("🏃 Starting training with COMPLETE dataset...")
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            '../models/saved_models/complete_dataset_model.h5',
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    # Train in smaller batches to avoid memory issues
    history = model.fit(
        X_train, y_train,
        batch_size=16,  # Smaller batch size for memory
        epochs=25,      # More epochs for better learning
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # 7. Save final model
    model.save('../models/saved_models/complete_dataset_model.h5')
    print("💾 Complete dataset model saved successfully!")
    
    # 8. Show results
    final_val_accuracy = history.history['val_accuracy'][-1]
    final_train_accuracy = history.history['accuracy'][-1]
    
    print(f"\n🎉 TRAINING WITH COMPLETE DATASET COMPLETE!")
    print(f"📊 Final Training Accuracy: {final_train_accuracy:.2%}")
    print(f"📊 Final Validation Accuracy: {final_val_accuracy:.2%}")
    
    # Compare with old model if exists
    try:
        old_model = tf.keras.models.load_model('../models/saved_models/simple_skin_model.h5')
        old_loss, old_accuracy = old_model.evaluate(X_val, y_val, verbose=0)
        improvement = final_val_accuracy - old_accuracy
        print(f"📈 ACCURACY IMPROVEMENT: +{improvement:.2%}!")
        print(f"   Old: {old_accuracy:.2%} → New: {final_val_accuracy:.2%}")
    except:
        print("📈 This is your first complete model!")
    
    return model, history

if __name__ == "__main__":
    create_complete_model()