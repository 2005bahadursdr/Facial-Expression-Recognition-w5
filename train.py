import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

def load_data(csv_path):
    print(f"Loading dataset from {csv_path}...")
    data = pd.read_csv(csv_path)
    
    pixels = data['pixels'].tolist()
    width, height = 48, 48
    
    X = []
    for pixel_sequence in pixels:
        face = [int(pixel) for pixel in pixel_sequence.split(' ')]
        face = np.asarray(face).reshape(width, height)
        X.append(face.astype('float32'))
        
    X = np.asarray(X)
    X = np.expand_dims(X, -1) # Add channel dimension (48, 48, 1)
    X /= 255.0 # Normalize pixel values to [0, 1]
    
    # One-hot encode using numpy
    y = np.eye(7)[data['emotion'].values]
    
    return X, y

def build_model():
    # Using an Artificial Neural Network (ANN) as requested.
    # Note: ANNs are much faster to train but will have fundamentally lower accuracy on images than CNNs.
    model = Sequential([
        Flatten(input_shape=(48, 48, 1)),
        
        Dense(1024, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(7, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == '__main__':
    csv_path = 'dataset/fer2013.csv'
    
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        exit(1)
        
    X, y = load_data(csv_path)
    
    # Split the dataset into training and validation sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_test.shape}")
    
    model = build_model()
    model.summary()
    
    print("Training model...")
    # Training for 30 epochs
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=30,
        validation_data=(X_test, y_test)
    )
    
    os.makedirs('models', exist_ok=True)
    model.save('models/emotion_model.h5')
    print("Model saved to models/emotion_model.h5")
