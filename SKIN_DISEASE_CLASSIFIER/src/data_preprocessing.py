import pandas as pd
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

class DataPreprocessor:
    def __init__(self):
        self.data_path = '../data/raw'  # CORRECT PATH
        self.metadata = None
        
    def load_metadata(self):
        """Load the dataset metadata"""
        try:
            metadata_path = os.path.join(self.data_path, 'HAM10000_metadata.csv')
            self.metadata = pd.read_csv(metadata_path)
            print("✅ Metadata loaded successfully!")
            print(f"Total images: {len(self.metadata)}")
            print("\nDisease distribution:")
            print(self.metadata['dx'].value_counts())
            return self.metadata
        except FileNotFoundError:
            print("❌ Metadata file not found. Please download the dataset first.")
            return None
    
    def explore_dataset(self):
        """Explore the dataset when available"""
        if self.metadata is not None:
            print("\n📊 Dataset Exploration:")
            print(f"Number of unique patients: {self.metadata['lesion_id'].nunique()}")
            print(f"Age range: {self.metadata['age'].min()} - {self.metadata['age'].max()}")
            print(f"Sex distribution:\n{self.metadata['sex'].value_counts()}")
            print(f"Localization:\n{self.metadata['localization'].value_counts().head(10)}")
    
    def prepare_for_training(self):
        """This will prepare data generators once images are available"""
        print("\n🎯 Ready for data preparation!")
        print("Once images are downloaded, we'll:")
        print("1. Load and resize images")
        print("2. Split into training/validation sets")
        print("3. Apply data augmentation")
        print("4. Create data generators")

def main():
    print("=== ENHANCED DATA PREPROCESSING ===")
    processor = DataPreprocessor()
    metadata = processor.load_metadata()
    
    if metadata is not None:
        processor.explore_dataset()
        processor.prepare_for_training()

if __name__ == "__main__":
    main()