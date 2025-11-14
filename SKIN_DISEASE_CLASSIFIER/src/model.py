import tensorflow as tf

class SkinDiseaseModel:
    def __init__(self):
        self.model = None
        
    def create_cnn_model(self):
        """Create a simple CNN model for skin disease classification"""
        model = tf.keras.Sequential([
            # First convolutional layer
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            tf.keras.layers.MaxPooling2D(2, 2),
            
            # Second convolutional layer
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            
            # Third convolutional layer
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            
            # Flatten and dense layers
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dense(7, activation='softmax')  # 7 disease classes
        ])
        
        # Compile the model
        model.compile(optimizer='adam',
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
        
        self.model = model
        return model

def main():
    print("=== CNN MODEL BUILDER ===")
    model_builder = SkinDiseaseModel()
    model = model_builder.create_cnn_model()
    print("✅ CNN Model created successfully!")
    print("\nModel Summary:")
    model.summary()

if __name__ == "__main__":
    main()