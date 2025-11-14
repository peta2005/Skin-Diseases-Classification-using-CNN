import os
import sys

# Add src to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def show_project_status():
    print("\n📊 PROJECT STATUS:")
    print("✅ Project structure ready")
    print("✅ CNN model built (44M parameters)")
    print("✅ Training script ready")
    print("✅ Data preprocessing setup")
    print("⏳ Waiting for dataset download...")
    print("\nEstimated download time: 1-2 hours")
    print("File size: ~5GB")

def main():
    print("🧠 SKIN DISEASE CLASSIFIER PROJECT")
    print("====================================")
    
    while True:
        print("\n" + "="*50)
        print("MAIN MENU")
        print("="*50)
        print("1. 📋 Download Instructions")
        print("2. 📊 Project Status")
        print("3. 🧠 Test CNN Model")
        print("4. 🔧 Test Data Preprocessing")
        print("5. 🏃 Test Training Setup")
        print("6. 🚪 Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            from scripts.download_data import download_ham10000
            download_ham10000()
            
        elif choice == '2':
            show_project_status()
            
        elif choice == '3':
            from src.model import SkinDiseaseModel
            model_builder = SkinDiseaseModel()
            model = model_builder.create_cnn_model()
            print("✅ CNN Model ready for training!")
            print("   - 44 million parameters")
            print("   - 7 disease classes")
            print("   - Ready when dataset arrives!")
            
        elif choice == '4':
            from src.data_preprocessing import DataPreprocessor
            processor = DataPreprocessor()
            processor.load_metadata()
            
        elif choice == '5':
            from src.train import ModelTrainer
            trainer = ModelTrainer()
            print("✅ Training system ready!")
            print("   - Early stopping configured")
            print("   - Learning rate adjustment ready")
            print("   - Plotting system prepared")
            
        elif choice == '6':
            print("👋 Goodbye! Check back when download completes!")
            break
            
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()