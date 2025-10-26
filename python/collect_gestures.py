#!/usr/bin/env python3
"""
Collect gesture data for multi-frame sign recognition
Records sequences of hand landmarks over time
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
from datetime import datetime

class GestureDataCollector:
    def __init__(self):
        # Define gestures to collect
        self.gestures = [
            'HELLO',
            'GOODBYE',
	    'THANK_YOU'
        ]
        
        self.current_gesture_idx = 0
        self.samples_collected = {}
        
        for gesture in self.gestures:
            self.samples_collected[gesture] = 0
        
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
        
        # Gesture recording
        self.is_recording = False
        self.current_sequence = []
        self.sequence_length = 30  # 30 frames = ~1 second at 30fps
        
        # Directories
        self.data_dir = 'python/data/gestures'
        os.makedirs(self.data_dir, exist_ok=True)
        
        self.load_existing_data()
    
    def load_existing_data(self):
        """Load existing collected samples count"""
        for gesture in self.gestures:
            gesture_file = os.path.join(self.data_dir, f'{gesture}.json')
            if os.path.exists(gesture_file):
                with open(gesture_file, 'r') as f:
                    data = json.load(f)
                    self.samples_collected[gesture] = len(data)
    
    def extract_landmarks(self, hand_landmarks):
        """Extract landmark coordinates as a flat array"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return landmarks
    
    def save_gesture(self, sequence, gesture):
        """Save a gesture sequence"""
        gesture_file = os.path.join(self.data_dir, f'{gesture}.json')
        
        # Load existing
        if os.path.exists(gesture_file):
            with open(gesture_file, 'r') as f:
                data = json.load(f)
        else:
            data = []
        
        # Add new sample
        sample = {
            'sequence': sequence,
            'gesture': gesture,
            'frames': len(sequence),
            'timestamp': datetime.now().isoformat()
        }
        data.append(sample)
        
        # Save
        with open(gesture_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.samples_collected[gesture] = len(data)
    
    def draw_ui(self, frame, hand_detected):
        """Draw the collection interface"""
        h, w, _ = frame.shape
        overlay = frame.copy()
        
        # Current gesture
        gesture = self.gestures[self.current_gesture_idx]
        cv2.rectangle(overlay, (0, 0), (w, 120), (40, 40, 40), -1)
        
        # Gesture name
        color = (0, 255, 0) if self.is_recording else (0, 255, 255)
        cv2.putText(overlay, f"Gesture: {gesture}", (20, 70),
                   cv2.FONT_HERSHEY_DUPLEX, 2.0, color, 3)
        
        # Sample count
        count = self.samples_collected[gesture]
        status_color = (0, 255, 0) if count >= 50 else (0, 165, 255)
        cv2.putText(overlay, f"Samples: {count}", (w - 250, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 2)
        
        # Recording indicator
        if self.is_recording:
            progress = len(self.current_sequence) / self.sequence_length
            
            # Recording text
            cv2.putText(overlay, "RECORDING", (20, 150),
                       cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)
            
            # Progress bar
            bar_w = 400
            bar_h = 30
            bar_x, bar_y = 20, 180
            
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + bar_w, bar_y + bar_h),
                         (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y),
                         (bar_x + int(bar_w * progress), bar_y + bar_h),
                         (0, 0, 255), -1)
            
            cv2.putText(overlay, f"{len(self.current_sequence)}/{self.sequence_length}",
                       (bar_x + 10, bar_y + 22),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Instructions
        cv2.rectangle(overlay, (0, h - 150), (w, h), (40, 40, 40), -1)
        
        instructions = [
            "HOLD R: Record gesture (perform motion while holding)",
            "LEFT/RIGHT: Change gesture  |  Q: Quit",
            f"Target: 50+ samples per gesture"
        ]
        
        y_pos = h - 110
        for inst in instructions:
            cv2.putText(overlay, inst, (20, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_pos += 30
        
        # Gesture descriptions
        descriptions = {
            'HELLO': 'Wave hand side to side',
	    'GOODBYE': 'Wave hand (like hello)',
            'THANK_YOU': 'Touch chin, move forward'
        }
        
        if gesture in descriptions:
            cv2.putText(frame, descriptions[gesture], (20, h - 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Hand indicator
        indicator_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.circle(frame, (w - 40, 140), 15, indicator_color, -1)
        
        # Blend
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        return frame
    
    def run(self):
        """Main collection loop"""
        print("="*60)
        print("Gesture Data Collector")
        print("="*60)
        print("\nGestures to collect:")
        for i, gesture in enumerate(self.gestures, 1):
            count = self.samples_collected[gesture]
            status = "✓" if count >= 50 else " "
            print(f"  {status} {i}. {gesture}: {count} samples")
        
        print("\n" + "="*60)
        
        # Camera selection
        print("\nDetecting cameras...")
        camera_idx = 0
        for i in range(3):
            cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    if w <= 1280:  # MacBook camera
                        camera_idx = i
                        print(f"Using camera {i}: {w}x{h}")
                        break
                cap.release()
        
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return -1
        
        print("\nCamera ready. Starting collection...\n")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process
            results = self.hands.process(rgb_frame)
            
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
                
                # Record if active
                if self.is_recording:
                    landmarks = self.extract_landmarks(hand_landmarks)
                    self.current_sequence.append(landmarks)
                    
                    # Check if sequence complete
                    if len(self.current_sequence) >= self.sequence_length:
                        gesture = self.gestures[self.current_gesture_idx]
                        self.save_gesture(self.current_sequence, gesture)
                        print(f"✓ Saved {gesture} (total: {self.samples_collected[gesture]})")
                        self.current_sequence = []
                        self.is_recording = False
            
            # Draw UI
            frame = self.draw_ui(frame, hand_detected)
            
            # Display
            cv2.imshow('Gesture Collection', frame)
            
            # Keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                break
            
            elif key == ord('r'):  # Hold R to record
                if hand_detected and not self.is_recording:
                    self.is_recording = True
                    self.current_sequence = []
                    print(f"Recording {self.gestures[self.current_gesture_idx]}...")
            
            elif key == 83 or key == ord('d'):  # RIGHT
                self.current_gesture_idx = (self.current_gesture_idx + 1) % len(self.gestures)
                print(f"\n→ {self.gestures[self.current_gesture_idx]}")
            
            elif key == 81 or key == ord('a'):  # LEFT
                self.current_gesture_idx = (self.current_gesture_idx - 1) % len(self.gestures)
                print(f"\n← {self.gestures[self.current_gesture_idx]}")
            
            # Stop recording if R released (key up is hard to detect, so use timeout)
            if self.is_recording and not hand_detected:
                self.is_recording = False
                self.current_sequence = []
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        
        # Stats
        print("\n" + "="*60)
        print("Collection Summary:")
        for gesture in self.gestures:
            count = self.samples_collected[gesture]
            status = "✓" if count >= 50 else " "
            print(f"  {status} {gesture}: {count} samples")
        print("="*60)
        
        return 0

def main():
    collector = GestureDataCollector()
    return collector.run()

if __name__ == "__main__":
    import sys
    sys.exit(main())
