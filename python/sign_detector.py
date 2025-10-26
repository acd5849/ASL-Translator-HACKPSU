#!/usr/bin/env python3
"""
Step 4: Real-Time ASL Sign Detector
Detect and recognize ASL signs in real-time using the trained model
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from collections import deque
import time

class ASLSignDetector:
    def __init__(self):
        # Load model
        print("Loading trained model...")
        self.model = tf.keras.models.load_model('python/models/asl_model.keras')
        self.labels = np.load('python/models/labels.npy', allow_pickle=True)
        print(f"Model loaded. Recognizing {len(self.labels)} signs: {list(self.labels)}")
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Prediction smoothing - use last N predictions
        self.prediction_buffer = deque(maxlen=10)
        self.confidence_threshold = 0.6
        
        # Word building
        self.detected_letters = []
        self.last_letter = None
        self.last_letter_time = 0
        self.letter_cooldown = 1.5  # seconds between same letter
        
    def extract_landmarks(self, hand_landmarks):
        """Extract landmark coordinates as a flat array"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks, dtype=np.float32)
    
    def predict_sign(self, landmarks):
        """Predict the ASL sign from landmarks"""
        # Reshape for model input
        landmarks = landmarks.reshape(1, -1)
        
        # Get prediction
        predictions = self.model.predict(landmarks, verbose=0)[0]
        
        # Get top prediction
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_letter = self.labels[predicted_idx]
        
        return predicted_letter, confidence, predictions
    
    def get_smoothed_prediction(self, letter, confidence):
        """Smooth predictions over time to reduce jitter"""
        self.prediction_buffer.append((letter, confidence))
        
        # Count votes for each letter
        votes = {}
        total_confidence = {}
        
        for pred_letter, pred_conf in self.prediction_buffer:
            if pred_conf >= self.confidence_threshold:
                votes[pred_letter] = votes.get(pred_letter, 0) + 1
                total_confidence[pred_letter] = total_confidence.get(pred_letter, 0) + pred_conf
        
        if not votes:
            return None, 0.0
        
        # Get most voted letter
        best_letter = max(votes, key=votes.get)
        avg_confidence = total_confidence[best_letter] / votes[best_letter]
        
        # Require at least 30% of buffer to agree
        if votes[best_letter] >= len(self.prediction_buffer) * 0.3:
            return best_letter, avg_confidence
        
        return None, 0.0
    
    def add_letter_to_word(self, letter):
        """Add detected letter to the word being built"""
        current_time = time.time()
        
        # Prevent duplicate letters too quickly
        if letter == self.last_letter:
            if current_time - self.last_letter_time < self.letter_cooldown:
                return False
        
        self.detected_letters.append(letter)
        self.last_letter = letter
        self.last_letter_time = current_time
        return True
    
    def draw_ui(self, frame, predicted_letter, confidence, predictions, hand_detected):
        """Draw the detection interface"""
        h, w, _ = frame.shape
        
        # Semi-transparent overlay
        overlay = frame.copy()
        
        # Top bar - Current prediction
        cv2.rectangle(overlay, (0, 0), (w, 100), (40, 40, 40), -1)
        
        if hand_detected and predicted_letter and confidence >= self.confidence_threshold:
            # Show predicted letter (large)
            color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
            cv2.putText(overlay, predicted_letter, (20, 70),
                       cv2.FONT_HERSHEY_DUPLEX, 2.5, color, 4)
            
            # Confidence bar
            bar_width = 200
            bar_height = 20
            bar_x, bar_y = w - bar_width - 20, 40
            
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + bar_width, bar_y + bar_height),
                         (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + int(bar_width * confidence), bar_y + bar_height),
                         color, -1)
            
            cv2.putText(overlay, f"{confidence*100:.0f}%",
                       (bar_x + 70, bar_y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.putText(overlay, "No sign detected", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 100, 100), 2)
        
        # Word being spelled
        word = ''.join(self.detected_letters[-20:])  # Last 20 letters
        if word:
            cv2.rectangle(overlay, (0, h - 120), (w, h - 60), (40, 40, 40), -1)
            cv2.putText(overlay, f"Word: {word}", (20, h - 80),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
        
        # Bottom bar - Instructions
        cv2.rectangle(overlay, (0, h - 60), (w, h), (40, 40, 40), -1)
        
        instructions = "SPACE: Add letter  |  S: Add space  |  BACKSPACE: Delete  |  ENTER: Clear  |  Q: Quit"
        cv2.putText(overlay, instructions, (20, h - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Top predictions (small, on the side)
        if predictions is not None:
            top_k = 5
            top_indices = np.argsort(predictions)[-top_k:][::-1]
            
            y_offset = 120
            for idx in top_indices:
                letter = self.labels[idx]
                conf = predictions[idx]
                
                if conf > 0.01:  # Only show if > 1%
                    bar_len = int(150 * conf)
                    color = (0, 255, 0) if idx == top_indices[0] else (100, 100, 100)
                    
                    cv2.rectangle(frame, (w - 170, y_offset),
                                 (w - 170 + bar_len, y_offset + 20),
                                 color, -1)
                    
                    cv2.putText(frame, f"{letter} {conf*100:.0f}%",
                               (w - 165, y_offset + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    
                    y_offset += 25
        
        # Hand detection indicator
        indicator_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.circle(frame, (30, 120), 12, indicator_color, -1)
        cv2.putText(frame, "Hand", (50, 127),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        return frame
    
    def select_camera(self):
        """Let user choose which camera to use"""
        print("\nDetecting available cameras...")
        available_cameras = []
        
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    available_cameras.append((i, w, h))
                    print(f"  [{i}] Camera {i}: {w}x{h}")
                cap.release()
        
        if not available_cameras:
            print("No cameras found!")
            return None
        
        if len(available_cameras) == 1:
            idx = available_cameras[0][0]
            print(f"\nUsing camera {idx}")
            return idx
        
        print("\nWhich camera? (0=MacBook, usually higher number=iPhone)")
        print("Enter camera number: ", end="")
        
        try:
            choice = int(input().strip())
            if any(cam[0] == choice for cam in available_cameras):
                return choice
            else:
                print(f"Invalid choice, using camera 0")
                return 0
        except:
            print("Invalid input, using camera 0")
            return 0
    
    def run(self):
        """Main detection loop"""
        print("="*60)
        print("ASL Sign Detector - Real-Time Recognition")
        print("="*60)
        
        # Select camera
        camera_idx = self.select_camera()
        if camera_idx is None:
            print("Error: Could not find any cameras")
            return -1
        
        print("\nControls:")
        print("  SPACE      - Manually add current letter to word")
        print("  S          - Add space")
        print("  BACKSPACE  - Delete last letter")
        print("  ENTER      - Clear word")
        print("  Q or ESC   - Quit")
        print("\nMake ASL signs with your hand to see recognition!")
        print("="*60 + "\n")
        
        # Open camera
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return -1
        
        print("Camera opened. Starting detection...\n")
        
        frame_count = 0
        fps_start_time = time.time()
        fps = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            frame_count += 1
            
            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            results = self.hands.process(rgb_frame)
            
            # Initialize prediction variables
            predicted_letter = None
            confidence = 0.0
            predictions = None
            hand_detected = False
            
            # Detect and classify
            if results.multi_hand_landmarks:
                hand_detected = True
                hand_landmarks = results.multi_hand_landmarks[0]
                
                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Extract and predict
                landmarks = self.extract_landmarks(hand_landmarks)
                predicted_letter, confidence, predictions = self.predict_sign(landmarks)
                
                # Smooth prediction
                predicted_letter, confidence = self.get_smoothed_prediction(
                    predicted_letter, confidence
                )
            else:
                # Clear buffer when no hand
                self.prediction_buffer.clear()
            
            # Draw UI
            frame = self.draw_ui(frame, predicted_letter, confidence, 
                                predictions, hand_detected)
            
            # FPS counter
            cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 100, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Display
            cv2.imshow('ASL Sign Detector', frame)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                print("\nQuitting...")
                break
            
            elif key == ord(' '):
                if predicted_letter and confidence >= self.confidence_threshold:
                    if self.add_letter_to_word(predicted_letter):
                        print(f"Added: {predicted_letter} -> {''.join(self.detected_letters)}")
            
            elif key == ord('s'):
                self.detected_letters.append(' ')
                print(f"Added space -> {''.join(self.detected_letters)}")
            
            elif key == 8 or key == 127:
                if self.detected_letters:
                    removed = self.detected_letters.pop()
                    print(f"Removed: {removed} -> {''.join(self.detected_letters)}")
            
            elif key == 13:
                if self.detected_letters:
                    final_word = ''.join(self.detected_letters)
                    print(f"\n{'='*60}")
                    print(f"Final word: {final_word}")
                    print(f"{'='*60}\n")
                    self.detected_letters = []
                    self.last_letter = None
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        
        # Final word
        if self.detected_letters:
            final_word = ''.join(self.detected_letters)
            print(f"\n{'='*60}")
            print(f"Final word: {final_word}")
            print(f"{'='*60}")
        
        print("\nSession complete!")
        
        return 0

def main():
    detector = ASLSignDetector()
    return detector.run()

if __name__ == "__main__":
    import sys
    sys.exit(main())
