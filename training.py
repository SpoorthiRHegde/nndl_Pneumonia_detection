import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# Import MobileNetV2 and its specific preprocessing function
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input 
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.model_selection import train_test_split
from PIL import Image
import cv2

# Set image dimensions
# MobileNetV2 requires a minimum input size (e.g., 96x96), 150x150 is fine.
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 10 # Keeping 10 epochs as requested

def load_and_preprocess_dataset():
    """
    Load images without initial normalization.
    The MobileNetV2 generator will handle the specific [-1, 1] scaling.
    """
    print("Loading dataset...")
    
    X = []  # Images
    y = []  # Labels (0 = NORMAL, 1 = PNEUMONIA)
    
    # Load NORMAL images (File loading logic remains the same)
    normal_path = 'dataset/NORMAL'
    if os.path.exists(normal_path):
        normal_images = [f for f in os.listdir(normal_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for img_name in normal_images:
            img_path = os.path.join(normal_path, img_name)
            try:
                # Load and preprocess image - KEEP values in [0, 255]
                img = Image.open(img_path).convert('RGB')
                img = img.resize((IMG_WIDTH, IMG_HEIGHT))
                img_array = np.array(img)  
                
                X.append(img_array)
                y.append(0)  # NORMAL class
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
        
        print(f"Loaded {len(normal_images)} normal images")
    
    # Load PNEUMONIA images (File loading logic remains the same)
    pneumonia_path = 'dataset/PNEUMONIA'
    if os.path.exists(pneumonia_path):
        pneumonia_images = [f for f in os.listdir(pneumonia_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for img_name in pneumonia_images:
            img_path = os.path.join(pneumonia_path, img_name)
            try:
                # Load and preprocess image - KEEP values in [0, 255]
                img = Image.open(img_path).convert('RGB')
                img = img.resize((IMG_WIDTH, IMG_HEIGHT))
                img_array = np.array(img)
                
                X.append(img_array)
                y.append(1)  # PNEUMONIA class
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
        
        print(f"Loaded {len(pneumonia_images)} pneumonia images")
    
    # Convert to numpy arrays, explicitly using float32 type
    X = np.array(X, dtype=np.float32) 
    y = np.array(y)
    
    print(f"Total dataset: {len(X)} images")
    print(f"Class distribution: {np.sum(y==0)} NORMAL, {np.sum(y==1)} PNEUMONIA")
    
    return X, y

def create_data_generators(X_train, y_train, X_test, y_test):
    """Create data generators using MobileNet's specific preprocessing."""
    
    # Use the MobileNetV2 preprocessing function
    # Note: rescale=1./255 is REMOVED, as preprocess_input handles the scaling to [-1, 1]
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Only the MobileNetV2 preprocessing function for validation
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    # Create generators from arrays
    train_generator = train_datagen.flow(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    test_generator = test_datagen.flow(
        X_test, y_test,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    return train_generator, test_generator

def build_mobilenet_model():
    """Build the MobileNetV2 Transfer Learning model."""

    # 1. Load the pre-trained MobileNetV2 base model
    # include_top=False: Excludes the final classification layer
    # weights='imagenet': Loads weights trained on ImageNet
    base_model = MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )

    # 2. Freeze the base model to prevent weights from being updated during training
    base_model.trainable = False

    # 3. Create a new model with the base and new classification layers
    model = Sequential([
        base_model,
        # Use GlobalAveragePooling2D instead of Flatten for stability
        GlobalAveragePooling2D(), 
        Dense(128, activation='relu'),
        Dropout(0.5), # Regularization
        # Final output layer for binary classification (Pneumonia/Normal)
        Dense(1, activation='sigmoid') 
    ])
    
    # 4. Compile the model
    # Use a low learning rate for fine-tuning the new top layers
    model.compile(
        optimizer=Adam(learning_rate=0.0001), 
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """Main training function"""
    
    X, y = load_and_preprocess_dataset()
    
    if len(X) == 0:
        raise ValueError("No images found in dataset directory!")
    
    # Split into train/test (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train)} images")
    print(f"Test set: {len(X_test)} images")
    
    # Create data generators (with MobileNet preprocessing)
    train_generator, test_generator = create_data_generators(X_train, y_train, X_test, y_test)
    
    # Build MobileNet Transfer Learning model
    model = build_mobilenet_model()
    
    # Callbacks
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True) 
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6) 
    
    print("Starting MobileNet Transfer Learning...")
    
    steps_per_epoch = len(X_train) // BATCH_SIZE
    validation_steps = len(X_test) // BATCH_SIZE
    
    # Train the model (Frozen layers)
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS, # Will run up to 10 epochs
        validation_data=test_generator,
        validation_steps=validation_steps,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Save the model
    model.save('pneumonia_mobilenet_model.h5')
    print("Model saved as pneumonia_mobilenet_model.h5")
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(test_generator, verbose=0)
    print(f"Final MobileNet Test Accuracy: {test_accuracy * 100:.2f}%")
    
    # Plotting history (omitted for brevity)
    # ...
    
    return model, history

if __name__ == '__main__':
    train_model()