#!/usr/bin/env python3
"""
Train Gesture Recognition Model
Uses LSTM to recognize hand movement sequences
"""

import json
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from datetime import datetime

class GestureModelTrainer:
    def __init__(self):
        self.data_dir = 'python/data/gestures'
        self.model_dir = 'python/models'
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.X = []  # Sequences
        self.y = []  # Labels
        
        self.label_encoder = LabelEncoder()
        self.model = None
        
        self.sequence_length = 30  # frames per gesture
        self.num_landmarks = 63  # 21 landmarks * 3 coords
        
    def load_data(self):
        """Load all collected gesture samples"""
        print("Loading gesture training data...")
        
        json_files = [f for f in os.listdir(self.data_dir) if f.endswith('.json')]
        
        if not json_files:
            print("Error: No gesture data found!")
            print(f"Please run python/collect_gestures.py first")
            return False
        
        for json_file in sorted(json_files):
            gesture = json_file.replace('.json', '')
            file_path = os.path.join(self.data_dir, json_file)
            
            with open(file_path, 'r') as f:
                samples = json.load(f)
            
            for sample in samples:
                sequence = sample['sequence']
                
                # Pad or truncate to fixed length
                if len(sequence) < self.sequence_length:
                    # Pad with zeros
                    padding = [[0] * self.num_landmarks] * (self.sequence_length - len(sequence))
                    sequence = sequence + padding
                elif len(sequence) > self.sequence_length:
                    # Truncate
                    sequence = sequence[:self.sequence_length]
                
                self.X.append(sequence)
                self.y.append(gesture)
            
            print(f"  {gesture}: {len(samples)} samples")
        
        print(f"\nTotal samples loaded: {len(self.X)}")
        print(f"Unique gestures: {len(set(self.y))}")
        
        if len(self.X) < 50:
            print("\n⚠️  Warning: Less than 50 total samples!")
            print("   Recommend collecting more data for better accuracy")
        
        return True
    
    def preprocess_data(self):
        """Prepare data for training"""
        print("\nPreprocessing data...")
        
        # Convert to numpy arrays
        self.X = np.array(self.X, dtype=np.float32)
        
        # Encode labels
        self.y = self.label_encoder.fit_transform(self.y)
        
        print(f"  Sequence shape: {self.X.shape}")
        print(f"  Labels shape: {self.y.shape}")
        print(f"  Number of gesture classes: {len(self.label_encoder.classes_)}")
        print(f"  Gestures: {list(self.label_encoder.classes_)}")
        
        return True
    
    def build_model(self):
        """Create the LSTM neural network for sequence recognition"""
        print("\nBuilding LSTM neural network...")
        
        num_classes = len(self.label_encoder.classes_)
        
        self.model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.sequence_length, self.num_landmarks)),
            
            # LSTM layers for sequence processing
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.3),
            
            layers.LSTM(32),
            layers.Dropout(0.2),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            
            # Output layer
            layers.Dense(num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\nModel Architecture:")
        self.model.summary()
        
        return True
    
    def train(self, epochs=100, batch_size=16):
        """Train the gesture model"""
        print("\n" + "="*60)
        print("Starting Gesture Training")
        print("="*60)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Callbacks
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=0.00001
        )
        
        # Train
        print(f"\nTraining for up to {epochs} epochs...")
        print("(Will stop early if not improving)\n")
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        # Evaluate
        print("\n" + "="*60)
        print("Final Evaluation")
        print("="*60)
        
        train_loss, train_acc = self.model.evaluate(X_train, y_train, verbose=0)
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\nTraining Accuracy: {train_acc*100:.2f}%")
        print(f"Test Accuracy: {test_acc*100:.2f}%")
        
        if test_acc < 0.70:
            print("\n⚠️  Warning: Test accuracy is below 70%")
            print("   Consider collecting more diverse samples")
            print("   Try different speeds, angles, and positions")
        elif test_acc >= 0.90:
            print("\n✓ Excellent! Model is highly accurate")
        else:
            print("\n✓ Good accuracy for gesture detection")
        
        return history, test_acc
    
    def save_model(self):
        """Save the trained gesture model"""
        print("\nSaving gesture model...")
        
        # Save Keras model
        model_path = os.path.join(self.model_dir, 'gesture_model.keras')
        self.model.save(model_path)
        print(f"  Model saved: {model_path}")
        
        # Save label encoder
        labels_path = os.path.join(self.model_dir, 'gesture_labels.npy')
        np.save(labels_path, self.label_encoder.classes_)
        print(f"  Labels saved: {labels_path}")
        
        # Save metadata
        metadata = {
            'num_classes': len(self.label_encoder.classes_),
            'classes': list(self.label_encoder.classes_),
            'sequence_length': self.sequence_length,
            'num_landmarks': self.num_landmarks,
            'created': datetime.now().isoformat()
        }
        
        metadata_path = os.path.join(self.model_dir, 'gesture_model_info.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  Metadata saved: {metadata_path}")
        
        return True
    
    def plot_training_history(self, history):
        """Plot training metrics"""
        print("\nGenerating training plots...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training')
        ax1.plot(history.history['val_accuracy'], label='Validation')
        ax1.set_title('Gesture Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss
        ax2.plot(history.history['loss'], label='Training')
        ax2.plot(history.history['val_loss'], label='Validation')
        ax2.set_title('Gesture Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = os.path.join(self.model_dir, 'gesture_training_history.png')
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        print(f"  Plot saved: {plot_path}")
        
        plt.close()
    
    def run(self):
        """Main training pipeline"""
        print("="*60)
        print("Gesture Model Trainer (LSTM)")
        print("="*60)
        
        # Load data
        if not self.load_data():
            return -1
        
        # Preprocess
        if not self.preprocess_data():
            return -1
        
        # Build model
        if not self.build_model():
            return -1
        
        # Train
        history, test_acc = self.train(epochs=100, batch_size=16)
        
        # Save
        self.save_model()
        
        # Plot
        self.plot_training_history(history)
        
        print("\n" + "="*60)
        print("Gesture Training Complete!")
        print("="*60)
        print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")
        print(f"\nGesture model ready!")
        print("Next: Create combined detector for letters + gestures")
        print("="*60)
        
        return 0

def main():
    trainer = GestureModelTrainer()
    return trainer.run()

if __name__ == "__main__":
    import sys
    sys.exit(main())
