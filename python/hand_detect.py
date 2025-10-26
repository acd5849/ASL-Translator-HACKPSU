#!/usr/bin/env python3
"""
Step 1: Basic hand detection with MediaPipe
Shows 21 hand landmarks in real-time
"""

import cv2
import mediapipe as mp
import sys

def main():
    print("=" * 50)
    print("Sign Language Detector - Hand Detection")
    print("=" * 50)
    print("Controls:")
    print("  'q' or ESC - Quit")
    print("  Space - Toggle landmark display")
    print("=" * 50)
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return -1
    
    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"\nCamera Info:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print("\nStarting detection...\n")
    
    frame_count = 0
    hands_detected_count = 0
    show_landmarks = True
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Flip for mirror effect (more natural)
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = hands.process(rgb_frame)
        
        # Draw hand landmarks
        hands_in_frame = 0
        if results.multi_hand_landmarks:
            hands_in_frame = len(results.multi_hand_landmarks)
            hands_detected_count += hands_in_frame
            
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get handedness (left or right)
                handedness = results.multi_handedness[hand_idx].classification[0].label
                
                if show_landmarks:
                    # Draw landmarks and connections
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                
                # Draw handedness label
                h, w, _ = frame.shape
                wrist = hand_landmarks.landmark[0]  # Wrist is landmark 0
                cx, cy = int(wrist.x * w), int(wrist.y * h)
                
                cv2.putText(frame, handedness, (cx - 30, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display info on frame
        frame_count += 1
        info_text = f"Hands: {hands_in_frame} | Frame: {frame_count}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if not show_landmarks:
            cv2.putText(frame, "Landmarks OFF (press Space)", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Display frame
        cv2.imshow('Hand Detection', frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC
            print("\nQuitting...")
            break
        elif key == ord(' '):  # Spacebar
            show_landmarks = not show_landmarks
            print(f"Landmarks: {'ON' if show_landmarks else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    
    # Print statistics
    print("\n" + "=" * 50)
    print("Session Statistics:")
    print(f"  Total frames: {frame_count}")
    print(f"  Hands detected: {hands_detected_count}")
    if frame_count > 0:
        print(f"  Detection rate: {100 * hands_detected_count / frame_count:.1f}%")
    print("=" * 50)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
