import tensorflow as tf
import os
import matplotlib.pyplot as plt

class ModelTrainer:
    def __init__(self):
        self.history = None
    
    def train_model(self, model, train_generator, val_generator, epochs=10):
        """Train the CNN model"""
        print("🚀 Starting model training...")
        
        # Callbacks to improve training
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=3)
        ]
        
        # Train the model
        self.history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ Training completed!")
        return self.history
    
    def plot_training(self):
        """Plot training history"""
        if self.history:
            plt.figure(figsize=(12, 4))
            
            # Plot accuracy
            plt.subplot(1, 2, 1)
            plt.plot(self.history.history['accuracy'], label='Training Accuracy')
            plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            # Plot loss
            plt.subplot(1, 2, 2)
            plt.plot(self.history.history['loss'], label='Training Loss')
            plt.plot(self.history.history['val_loss'], label='Validation Loss')
            plt.title('Model Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('../models/saved_models/training_history.png')
            plt.show()

def main():
    print("=== MODEL TRAINER ===")
    print("This will train the CNN once dataset is ready!")
    trainer = ModelTrainer()
    print("✅ Trainer ready!")

if __name__ == "__main__":
    main()