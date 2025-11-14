import tensorflow as tf
from model import SkinDiseaseModel
from data_preprocessing import DataPreprocessor
import os
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_memory_efficient_model():
    """Train improved model without memory issues"""
    print("🚀 MEMORY-EFFICIENT IMPROVED TRAINING")
    print("=" * 50)
    
    # 1. Load metadata
    processor = DataPreprocessor()
    metadata = processor.load_metadata()
    
    if metadata is None:
        print("❌ Failed to load metadata")
        return
    
    # 2. Filter to only available images
    image_folder = '../data/raw/HAM10000_images_part_1'
    available_files = set(os.listdir(image_folder))
    filtered_metadata = metadata[metadata['image_id'].apply(lambda x: f"{x}.jpg" in available_files)]
    
    print(f"✅ Training with {len(filtered_metadata)} available images")
    
    # 3. Create POWERFUL data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest',
        validation_split=0.2
    )
    
    # 4. Create data generators (MEMORY EFFICIENT!)
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=filtered_metadata,
        directory=image_folder,
        x_col='image_id',
        y_col='dx',
        target_size=(224, 224),
        batch_size=16,  # Smaller batch size for memory
        class_mode='categorical',
        subset='training',
        validate_filenames=False
    )
    
    val_generator = train_datagen.flow_from_dataframe(
        dataframe=filtered_metadata,
        directory=image_folder,
        x_col='image_id',
        y_col='dx',
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical',
        subset='validation',
        validate_filenames=False
    )
    
    print(f"✅ Training samples: {train_generator.samples}")
    print(f"✅ Validation samples: {val_generator.samples}")
    
    # 5. Create improved model architecture
    model = tf.keras.Sequential([
        # First conv block
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Second conv block  
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Third conv block
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Fourth conv block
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
    
    # 6. Compile with better optimizer
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("🧠 Model Architecture:")
    model.summary()
    
    # 7. Callbacks for better training
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            '../models/saved_models/improved_skin_model.h5', 
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    # 8. Train the model
    print("🏃 Starting training (Memory Efficient)...")
    history = model.fit(
        train_generator,
        epochs=25,  # Train for more epochs
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # 9. Save final model
    model.save('../models/saved_models/final_improved_model.h5')
    print("💾 Improved model saved successfully!")
    
    # 10. Show results
    final_val_accuracy = history.history['val_accuracy'][-1]
    final_train_accuracy = history.history['accuracy'][-1]
    
    print(f"\n🎉 TRAINING COMPLETE!")
    print(f"📊 Final Training Accuracy: {final_train_accuracy:.2%}")
    print(f"📊 Final Validation Accuracy: {final_val_accuracy:.2%}")
    
    return model, history

if __name__ == "__main__":
    create_memory_efficient_model()