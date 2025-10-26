#!/usr/bin/env python3
"""
Step 2: ASL Data Collection Tool
Collect hand landmark data for training the sign language model
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
from datetime import datetime

class ASLDataCollector:
    def __init__(self):
        # ASL alphabet (we'll skip J and Z as they require motion)
        self.letters = list('ABCDEFGHIKLMNOPQRSTUVWXY')
        self.current_letter_idx = 0
        self.samples_collected = {}
        
        # Initialize counts
        for letter in self.letters:
            self.samples_collected[letter] = 0
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only one hand for clearer data
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Create data directory
        self.data_dir = 'python/data'
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Load existing data if any
        self.load_existing_data()
        
    def load_existing_data(self):
        """Load existing collected samples count"""
        for letter in self.letters:
            letter_file = os.path.join(self.data_dir, f'{letter}.json')
            if os.path.exists(letter_file):
                with open(letter_file, 'r') as f:
                    data = json.load(f)
                    self.samples_collected[letter] = len(data)
    
    def extract_landmarks(self, hand_landmarks):
        """Extract landmark coordinates as a flat array"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return landmarks
    
    def save_sample(self, landmarks, letter):
        """Save a sample to the data file"""
        letter_file = os.path.join(self.data_dir, f'{letter}.json')
        
        # Load existing data
        if os.path.exists(letter_file):
            with open(letter_file, 'r') as f:
                data = json.load(f)
        else:
            data = []
        
        # Add new sample
        sample = {
            'landmarks': landmarks,
            'letter': letter,
            'timestamp': datetime.now().isoformat()
        }
        data.append(sample)
        
        # Save
        with open(letter_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.samples_collected[letter] = len(data)
    
    def draw_ui(self, frame):
        """Draw the collection interface"""
        h, w, _ = frame.shape
        
        # Semi-transparent overlay for UI
        overlay = frame.copy()
        
        # Top bar - current letter (large)
        current_letter = self.letters[self.current_letter_idx]
        cv2.rectangle(overlay, (0, 0), (w, 120), (40, 40, 40), -1)
        cv2.putText(overlay, f"Sign: {current_letter}", (20, 80),
                   cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 255, 255), 4)
        
        # Sample count
        count = self.samples_collected[current_letter]
        color = (0, 255, 0) if count >= 100 else (0, 165, 255)
        cv2.putText(overlay, f"Samples: {count}", (w - 250, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        
        # Bottom bar - instructions
        cv2.rectangle(overlay, (0, h - 100), (w, h), (40, 40, 40), -1)
        
        instructions = [
            "SPACE: Save sample  |  LEFT/RIGHT: Change letter  |  Q: Quit",
            f"Progress: {self.current_letter_idx + 1}/{len(self.letters)} letters"
        ]
        
        cv2.putText(overlay, instructions[0], (20, h - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(overlay, instructions[1], (20, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Progress bar
        total_samples = sum(self.samples_collected.values())
        target_samples = len(self.letters) * 100
        progress = min(total_samples / target_samples, 1.0)
        
        bar_width = w - 40
        bar_height = 20
        bar_x, bar_y = 20, h - 120
        
        cv2.rectangle(overlay, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), 
                     (60, 60, 60), -1)
        cv2.rectangle(overlay, (bar_x, bar_y), 
                     (bar_x + int(bar_width * progress), bar_y + bar_height), 
                     (0, 255, 0), -1)
        
        cv2.putText(overlay, f"{total_samples}/{target_samples} total", 
                   (bar_x + 10, bar_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Letter reference in corner (small)
        all_letters = ' '.join(self.letters)
        cv2.putText(frame, all_letters, (w - 500, h - 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        return frame
    
    def run(self):
        """Main collection loop"""
        print("=" * 60)
        print("ASL Data Collection Tool")
        print("=" * 60)
        print("\nControls:")
        print("  SPACE     - Save current hand position as sample")
        print("  LEFT/RIGHT - Navigate between letters")
        print("  Q or ESC  - Quit and save")
        print("\nTarget: 100+ samples per letter")
        print("=" * 60)
        
        # Open camera (use index 1 for MacBook camera)
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return -1
        
        print("\nCamera opened. Starting collection...\n")
        
        hand_detected = False
        last_save_time = 0
        save_cooldown = 0.3  # seconds between saves
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            results = self.hands.process(rgb_frame)
            
            # Check if hand detected
            current_landmarks = None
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
                
                # Extract landmarks for saving
                current_landmarks = self.extract_landmarks(hand_landmarks)
                
                # Green indicator - hand detected
                cv2.circle(frame, (30, 150), 15, (0, 255, 0), -1)
            else:
                # Red indicator - no hand
                cv2.circle(frame, (30, 150), 15, (0, 0, 255), -1)
            
            # Draw UI
            frame = self.draw_ui(frame)
            
            # Display
            cv2.imshow('ASL Data Collection', frame)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                print("\nQuitting...")
                break
            
            elif key == ord(' '):  # SPACE - save sample
                current_time = cv2.getTickCount() / cv2.getTickFrequency()
                
                if hand_detected and current_landmarks and (current_time - last_save_time) > save_cooldown:
                    letter = self.letters[self.current_letter_idx]
                    self.save_sample(current_landmarks, letter)
                    last_save_time = current_time
                    print(f"✓ Saved sample for '{letter}' (total: {self.samples_collected[letter]})")
                
                elif not hand_detected:
                    print("✗ No hand detected!")
            
            elif key == 83 or key == ord('d'):  # RIGHT arrow or D
                self.current_letter_idx = (self.current_letter_idx + 1) % len(self.letters)
                print(f"\n→ Switched to letter: {self.letters[self.current_letter_idx]}")
            
            elif key == 81 or key == ord('a'):  # LEFT arrow or A
                self.current_letter_idx = (self.current_letter_idx - 1) % len(self.letters)
                print(f"\n← Switched to letter: {self.letters[self.current_letter_idx]}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        
        # Print final statistics
        print("\n" + "=" * 60)
        print("Collection Summary:")
        print("=" * 60)
        
        total = 0
        for letter in self.letters:
            count = self.samples_collected[letter]
            total += count
            status = "✓" if count >= 100 else " "
            print(f"  {status} {letter}: {count:3d} samples")
        
        print(f"\nTotal samples collected: {total}")
        print(f"Data saved to: {self.data_dir}/")
        print("=" * 60)
        
        return 0

def main():
    collector = ASLDataCollector()
    return collector.run()

if __name__ == "__main__":
    import sys
    sys.exit(main())
