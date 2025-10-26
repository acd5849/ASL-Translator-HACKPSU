#!/usr/bin/env python3
"""
Combined ASL Detector - Letters + Gestures
Real-time detection of both individual letters and gesture phrases
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from collections import deque
import time

class CombinedASLDetector:
    def __init__(self):
        # Load letter model
        print("Loading letter recognition model...")
        self.letter_model = tf.keras.models.load_model('python/models/asl_model.keras')
        self.letter_labels = np.load('python/models/labels.npy', allow_pickle=True)
        print(f"  ✓ {len(self.letter_labels)} letters loaded")
        
        # Load gesture model
        print("Loading gesture recognition model...")
        self.gesture_model = tf.keras.models.load_model('python/models/gesture_model.keras')
        self.gesture_labels = np.load('python/models/gesture_labels.npy', allow_pickle=True)
        print(f"  ✓ {len(self.gesture_labels)} gestures loaded: {list(self.gesture_labels)}")
        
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
        
        # Letter prediction
        self.letter_buffer = deque(maxlen=10)
        self.letter_threshold = 0.6
        
        # Gesture recognition
        self.gesture_sequence = deque(maxlen=30)
        self.gesture_threshold = 0.7
        self.last_gesture_time = 0
        self.gesture_cooldown = 3.0
        
        # Word building
        self.detected_text = []
        self.last_letter = None
        self.last_letter_time = 0
        self.letter_cooldown = 1.5
        
        # Mode
        self.mode = 'letter'
        
    def extract_landmarks(self, hand_landmarks):
        """Extract landmark coordinates as a flat array"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks, dtype=np.float32)
    
    def predict_letter(self, landmarks):
        """Predict ASL letter"""
        landmarks = landmarks.reshape(1, -1)
        predictions = self.letter_model.predict(landmarks, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_letter = self.letter_labels[predicted_idx]
        return predicted_letter, confidence
    
    def predict_gesture(self, sequence):
        """Predict gesture from sequence"""
        if len(sequence) < 30:
            padding = [[0] * 63] * (30 - len(sequence))
            sequence = list(sequence) + padding
        
        sequence = np.array(sequence).reshape(1, 30, 63)
        predictions = self.gesture_model.predict(sequence, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        predicted_gesture = self.gesture_labels[predicted_idx]
        return predicted_gesture, confidence
    
    def get_smoothed_letter(self, letter, confidence):
        """Smooth letter predictions"""
        self.letter_buffer.append((letter, confidence))
        
        votes = {}
        total_confidence = {}
        
        for pred_letter, pred_conf in self.letter_buffer:
            if pred_conf >= self.letter_threshold:
                votes[pred_letter] = votes.get(pred_letter, 0) + 1
                total_confidence[pred_letter] = total_confidence.get(pred_letter, 0) + pred_conf
        
        if not votes:
            return None, 0.0
        
        best_letter = max(votes, key=votes.get)
        avg_confidence = total_confidence[best_letter] / votes[best_letter]
        
        if votes[best_letter] >= len(self.letter_buffer) * 0.3:
            return best_letter, avg_confidence
        
        return None, 0.0
    
    def add_to_text(self, text):
        """Add letter or gesture to the output text"""
        current_time = time.time()
        
        if len(text) == 1:
            if text == self.last_letter:
                if current_time - self.last_letter_time < self.letter_cooldown:
                    return False
            self.last_letter = text
            self.last_letter_time = current_time
        
        self.detected_text.append(text)
        return True
    
    def draw_ui(self, frame, letter_pred, letter_conf, gesture_pred, gesture_conf, hand_detected):
        """Draw the detection interface"""
        h, w, _ = frame.shape
        overlay = frame.copy()
        
        # Top bar - taller and cleaner
        cv2.rectangle(overlay, (0, 0), (w, 180), (40, 40, 40), -1)
        
        # Mode indicator (top left)
        mode_color = (0, 255, 255) if self.mode == 'letter' else (255, 128, 0)
        cv2.putText(overlay, f"MODE: {self.mode.upper()}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, mode_color, 2)
        
        # Divider line
        cv2.line(overlay, (20, 60), (w - 20, 60), (80, 80, 80), 2)
        
        # Letter prediction (left side)
        if hand_detected and letter_pred and letter_conf >= self.letter_threshold:
            color = (0, 255, 0) if letter_conf > 0.8 else (0, 255, 255)
            # Big letter
            cv2.putText(overlay, letter_pred, (40, 130),
                       cv2.FONT_HERSHEY_DUPLEX, 2.5, color, 4)
            # Confidence below
            cv2.putText(overlay, f"{letter_conf*100:.0f}%", (45, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(overlay, "---", (40, 130),
                       cv2.FONT_HERSHEY_DUPLEX, 2.5, (100, 100, 100), 4)
            cv2.putText(overlay, "No letter", (35, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        
        # Vertical divider
        cv2.line(overlay, (w // 2, 60), (w // 2, 180), (80, 80, 80), 2)
        
        # Gesture status (right side)
        if self.mode == 'gesture':
            # Recording progress
            progress = len(self.gesture_sequence) / 30.0
            color = (255, 128, 0)
            
            cv2.putText(overlay, "GESTURE", (w // 2 + 40, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
            
            # Progress bar
            bar_w = 200
            bar_h = 25
            bar_x = w // 2 + 40
            bar_y = 120
            
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + bar_w, bar_y + bar_h),
                         (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + int(bar_w * progress), bar_y + bar_h),
                         color, -1)
            
            cv2.putText(overlay, f"{len(self.gesture_sequence)}/30", 
                       (bar_x + 70, bar_y + 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show detected gesture
            if gesture_pred and gesture_conf >= self.gesture_threshold:
                cv2.putText(overlay, gesture_pred, (bar_x, bar_y + 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            # Show gesture mode is available
            cv2.putText(overlay, "Press 'G' for", (w // 2 + 60, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
            cv2.putText(overlay, "Gesture Mode", (w // 2 + 60, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
        
        # Hand detection indicator (top right corner)
        indicator_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.circle(overlay, (w - 50, 35), 18, indicator_color, -1)
        cv2.putText(overlay, "Hand" if hand_detected else "----", 
                   (w - 90, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Detected text area (larger)
        text = ''.join(self.detected_text[-40:])
        if text:
            cv2.rectangle(overlay, (0, h - 160), (w, h - 90), (40, 40, 40), -1)
            
            # Split long text into lines if needed
            if len(text) > 50:
                line1 = text[-50:-25] if len(text) > 50 else ""
                line2 = text[-25:]
                cv2.putText(overlay, line1, (20, h - 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
                cv2.putText(overlay, line2, (20, h - 105),
                           cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2)
            else:
                cv2.putText(overlay, text, (20, h - 115),
                           cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
        
        # Instructions bar (cleaner, organized)
        cv2.rectangle(overlay, (0, h - 90), (w, h), (40, 40, 40), -1)
        
        if self.mode == 'letter':
            # Letter mode instructions
            inst1 = "SPACE: Add letter  |  S: Add space  |  G: Gesture mode"
            inst2 = "BACKSPACE: Delete  |  ENTER: Clear  |  Q: Quit"
        else:
            # Gesture mode instructions
            inst1 = "Hold hand steady to record gesture (1 second)"
            inst2 = "L: Letter mode  |  BACKSPACE: Delete  |  ENTER: Clear  |  Q: Quit"
        
        cv2.putText(overlay, inst1, (20, h - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        cv2.putText(overlay, inst2, (20, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        return frame
    
    def select_camera(self):
        """Camera selector"""
        print("\nDetecting cameras...")
        available = []
        
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    available.append((i, w, h))
                    print(f"  [{i}] {w}x{h}")
                cap.release()
        
        if not available:
            return None
        
        if len(available) == 1:
            return available[0][0]
        
        print("\nChoose camera (0-4): ", end="")
        try:
            choice = int(input().strip())
            if any(c[0] == choice for c in available):
                return choice
        except:
            pass
        
        return 0
    
    def run(self):
        """Main detection loop"""
        print("="*60)
        print("Combined ASL Detector - Letters + Gestures")
        print("="*60)
        
        camera_idx = self.select_camera()
        if camera_idx is None:
            print("Error: No camera found")
            return -1
        
        print("\nControls:")
        print("  Letter Mode:")
        print("    SPACE - Add current letter")
        print("    S - Add space")
        print("    G - Switch to gesture mode")
        print("  Gesture Mode:")
        print("    Hold hand steady to record")
        print("    L - Switch to letter mode")
        print("  Both Modes:")
        print("    BACKSPACE - Delete last item")
        print("    ENTER - Clear all")
        print("    Q - Quit")
        print("="*60 + "\n")
        
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return -1
        
        print("Camera ready. Starting detection...\n")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results = self.hands.process(rgb_frame)
            
            letter_pred = None
            letter_conf = 0.0
            gesture_pred = None
            gesture_conf = 0.0
            hand_detected = False
            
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
                
                landmarks = self.extract_landmarks(hand_landmarks)
                
                # Letter mode - predict letter
                if self.mode == 'letter':
                    letter_pred, letter_conf = self.predict_letter(landmarks)
                    letter_pred, letter_conf = self.get_smoothed_letter(letter_pred, letter_conf)
                
                # Gesture mode - collect sequence
                elif self.mode == 'gesture':
                    self.gesture_sequence.append(landmarks.tolist())
                    
                    # Predict when we have enough frames
                    if len(self.gesture_sequence) >= 30:
                        current_time = time.time()
                        if current_time - self.last_gesture_time > self.gesture_cooldown:
                            gesture_pred, gesture_conf = self.predict_gesture(self.gesture_sequence)
                            
                            if gesture_conf >= self.gesture_threshold:
                                self.detected_text.append(f" {gesture_pred} ")
                                print(f"Gesture detected: {gesture_pred} ({gesture_conf*100:.0f}%)")
                                self.last_gesture_time = current_time
                                self.gesture_sequence.clear()
            else:
                self.letter_buffer.clear()
                if self.mode == 'gesture':
                    self.gesture_sequence.clear()
            
            # Draw UI
            frame = self.draw_ui(frame, letter_pred, letter_conf, gesture_pred, gesture_conf, hand_detected)
            
            cv2.imshow('Combined ASL Detector', frame)
            
            # Keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                break
            
            elif key == ord(' ') and self.mode == 'letter':
                if letter_pred and letter_conf >= self.letter_threshold:
                    if self.add_to_text(letter_pred):
                        print(f"Added: {letter_pred} -> {''.join(self.detected_text)}")
            
            elif key == ord('s'):
                self.detected_text.append(' ')
                print(f"Added space")
            
            elif key == ord('g'):
                self.mode = 'gesture'
                self.gesture_sequence.clear()
                print("\n-> Switched to GESTURE mode")
            
            elif key == ord('l'):
                self.mode = 'letter'
                self.letter_buffer.clear()
                print("\n-> Switched to LETTER mode")
            
            elif key == 8 or key == 127:
                if self.detected_text:
                    removed = self.detected_text.pop()
                    print(f"Removed: {removed}")
            
            elif key == 13:
                if self.detected_text:
                    final = ''.join(self.detected_text)
                    print(f"\n{'='*60}")
                    print(f"Final text: {final}")
                    print(f"{'='*60}\n")
                    self.detected_text = []
        
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        
        if self.detected_text:
            final = ''.join(self.detected_text)
            print(f"\n{'='*60}")
            print(f"Final text: {final}")
            print(f"{'='*60}")
        
        print("\nSession complete!")
        return 0

def main():
    detector = CombinedASLDetector()
    return detector.run()

if __name__ == "__main__":
    import sys
    sys.exit(main())
