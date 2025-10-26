#!/usr/bin/env python3
"""
Download and process ASL Alphabet dataset
Uses the ASL Alphabet dataset (images) and converts to landmarks
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
from pathlib import Path
from tqdm import tqdm

class ASLDatasetDownloader:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5
        )
        
        self.data_dir = 'python/data'
        self.dataset_dir = 'python/dataset_images'
        os.makedirs(self.data_dir, exist_ok=True)
    
    def extract_landmarks_from_image(self, image_path):
        """Extract hand landmarks from an image"""
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        # Convert to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process
        results = self.hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            return landmarks
        
        return None
    
    def process_dataset(self, dataset_path):
        """Process images and extract landmarks"""
        print("\n" + "="*60)
        print("Processing Kaggle ASL Dataset Images")
        print("="*60)
        
        train_dir = Path(dataset_path)
        
        if not train_dir.exists():
            print(f"✗ Directory not found: {train_dir}")
            return False
        
        # Get all letter directories
        letter_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
        
        if not letter_dirs:
            print("✗ No letter directories found")
            return False
        
        print(f"\nFound {len(letter_dirs)} directories")
        print(f"Processing from: {train_dir}\n")
        
        total_processed = 0
        total_failed = 0
        
        for letter_dir in letter_dirs:
            letter_name = letter_dir.name
            
            # Skip non-letter folders
            if letter_name.lower() in ['del', 'nothing', 'space']:
                print(f"Skipping: {letter_name}")
                continue
            
            # Only process single letters
            if len(letter_name) == 1 and letter_name.isalpha():
                letter = letter_name.upper()
            else:
                print(f"Skipping: {letter_name} (not a single letter)")
                continue
            
            print(f"\nProcessing letter: {letter}")
            
            # Find all images
            image_files = (list(letter_dir.glob("*.jpg")) + 
                          list(letter_dir.glob("*.JPG")) +
                          list(letter_dir.glob("*.png")) + 
                          list(letter_dir.glob("*.PNG")))
            
            if not image_files:
                print(f"  ✗ No images found")
                continue
            
            print(f"  Found {len(image_files)} images")
            
            samples = []
            failed = 0
            
            # Process 300 images per letter (good balance)
            num_to_process = len(image_files)
            
            for image_path in tqdm(image_files[:num_to_process], 
                                  desc=f"  Extracting {letter}", ncols=70):
                landmarks = self.extract_landmarks_from_image(image_path)
                
                if landmarks:
                    sample = {
                        'landmarks': landmarks,
                        'letter': letter,
                        'source': 'kaggle_dataset'
                    }
                    samples.append(sample)
                else:
                    failed += 1
            
            # Save to JSON
            if samples:
                output_file = os.path.join(self.data_dir, f"{letter}.json")
                
                # Merge with existing manually collected data
                existing_samples = []
                if os.path.exists(output_file):
                    with open(output_file, 'r') as f:
                        existing_samples = json.load(f)
                    print(f"  ℹ Found {len(existing_samples)} existing manual samples")
                
                # Combine
                all_samples = existing_samples + samples
                
                with open(output_file, 'w') as f:
                    json.dump(all_samples, f, indent=2)
                
                total_count = len(all_samples)
                new_count = len(samples)
                print(f"  ✓ Total: {total_count} samples ({new_count} from dataset, {failed} failed)")
                
                total_processed += new_count
                total_failed += failed
            else:
                print(f"  ✗ No valid samples extracted")
        
        print("\n" + "="*60)
        print("Processing Complete!")
        print("="*60)
        
        if total_processed + total_failed > 0:
            print(f"\nDataset samples extracted: {total_processed}")
            print(f"Failed extractions: {total_failed}")
            print(f"Success rate: {100 * total_processed / (total_processed + total_failed):.1f}%")
        
        print(f"\nData saved to: {self.data_dir}/")
        print("\n🚀 Next step: python3 python/train_model.py")
        print("="*60)
        
        return True
    
    def run(self, process_only=False):
        """Main execution"""
        print("="*60)
        print("ASL Dataset Processor")
        print("="*60)
        
        # Look for dataset directory
        possible_paths = [
            Path(self.dataset_dir) / "asl_alphabet_train" / "asl_alphabet_train" / "asl_alphabet_train",
            Path(self.dataset_dir) / "asl_alphabet_train" / "asl_alphabet_train",
            Path(self.dataset_dir) / "asl_alphabet_train",
        ]
        
        dataset_path = None
        for path in possible_paths:
            if path.exists():
                # Check if it has letter folders
                subdirs = [d.name for d in path.iterdir() if d.is_dir()]
                if any(len(d) == 1 and d.isalpha() for d in subdirs):
                    dataset_path = path
                    print(f"\n✓ Found dataset at: {path}")
                    print(f"  Letter folders: {sorted([d for d in subdirs if len(d)==1 and d.isalpha()])}")
                    break
        
        if dataset_path:
            self.process_dataset(dataset_path)
        else:
            print("\n✗ Could not find dataset directory with letter folders")
            print("\nSearched in:")
            for path in possible_paths:
                print(f"  - {path} {'(exists)' if path.exists() else '(not found)'}")
            return -1
        
        self.hands.close()
        return 0

def main():
    import sys
    process_only = "--process" in sys.argv
    
    downloader = ASLDatasetDownloader()
    return downloader.run(process_only)

if __name__ == "__main__":
    import sys
    sys.exit(main())
