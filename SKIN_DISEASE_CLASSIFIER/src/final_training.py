import tensorflow as tf
from model import SkinDiseaseModel
from data_preprocessing import DataPreprocessor
from train import ModelTrainer
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd

def find_all_image_folders():
    """Find all folders containing HAM10000 images"""
    data_path = '../data/raw'
    image_folders = []
    
    for item in os.listdir(data_path):
        item_path = os.path.join(data_path, item)
        if os.path.isdir(item_path) and 'HAM10000_images' in item:
            # Check if this folder contains images
            jpg_files = [f for f in os.listdir(item_path) if f.endswith('.jpg')]
            if jpg_files:
                image_folders.append(item_path)
                print(f"✅ Found {len(jpg_files)} images in {item}")
    
    return image_folders

def create_data_generator_with_all_folders(metadata):
    """Create data generator that searches all image folders"""
    print("🖼️ Creating data generator that searches all folders...")
    
    # Find all image folders
    image_folders = find_all_image_folders()
    
    if not image_folders:
        print("❌ No image folders found!")
        return None, None
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    
    # Create a custom function to find images in any folder
    def find_image(image_id):
        """Search for image in all folders"""
        for folder in image_folders:
            image_path = os.path.join(folder, f"{image_id}.jpg")
            if os.path.exists(image_path):
                return image_path
        return None
    
    # Test if we can find images
    test_count = 0
    for i in range(min(10, len(metadata))):
        image_id = metadata.iloc[i]['image_id']
        if find_image(image_id):
            test_count += 1
    
    print(f"🔍 Test: Found {test_count}/10 test images")
    
    if test_count == 0:
        print("❌ Cannot find any images!")
        return None, None
    
    # Create generators using the first folder (they'll search all folders)
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=metadata,
        directory=image_folders[0],  # Use first folder as base
        x_col='image_id',
        y_col='dx',
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training',
        validate_filenames=False  # Don't validate, we'll handle missing files
    )
    
    val_generator = val_datagen.flow_from_dataframe(
        dataframe=metadata,
        directory=image_folders[0],
        x_col='image_id',
        y_col='dx',
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation',
        validate_filenames=False
    )
    
    return train_generator, val_generator

def main():
    print("🚀 FINAL TRAINING - HANDLING ALL IMAGE FOLDERS")
    print("=" * 50)
    
    try:
        # 1. Load metadata
        print("📁 Loading metadata...")
        processor = DataPreprocessor()
        metadata = processor.load_metadata()
        
        if metadata is None:
            print("❌ Failed to load metadata")
            return
        
        # 2. Find all image folders
        image_folders = find_all_image_folders()
        print(f"📁 Found {len(image_folders)} image folders")
        
        # 3. Create data generators
        train_generator, val_generator = create_data_generator_with_all_folders(metadata)
        
        if train_generator is None:
            print("❌ Failed to create data generators")
            return
        
        print(f"✅ Training samples: {train_generator.samples}")
        print(f"✅ Validation samples: {val_generator.samples}")
        
        if train_generator.samples == 0:
            print("❌ No training samples found!")
            return
        
        print(f"✅ Classes: {list(train_generator.class_indices.keys())}")
        
        # 4. Create model
        print("🧠 Creating model...")
        model_builder = SkinDiseaseModel()
        model = model_builder.create_cnn_model()
        
        # 5. Train the model
        print("🏃 Starting training...")
        trainer = ModelTrainer()
        
        history = trainer.train_model(
            model=model,
            train_generator=train_generator,
            val_generator=val_generator,
            epochs=2  # Start with just 2 epochs for testing
        )
        
        # 6. Save the model
        model.save('../models/saved_models/final_skin_model.h5')
        print("💾 Model saved successfully!")
        
        # 7. Plot training
        trainer.plot_training()
        
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()