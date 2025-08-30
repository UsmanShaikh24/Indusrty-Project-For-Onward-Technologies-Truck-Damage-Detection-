#!/usr/bin/env python3
"""
🚀 Quick Start Training Script
Runs the YOLOv8L training pipeline immediately for 90% accuracy
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from train_yolov8l_90_accuracy import YOLOv8L90AccuracyTrainer

def main():
    print("🚀 QUICK START: YOLOv8L Training for 90% Accuracy")
    print("="*60)
    print("Starting training pipeline immediately...")
    print("="*60)
    
    # Check if dataset exists
    dataset_path = "Car Damage Detection.v4i.yolov8"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory '{dataset_path}' not found!")
        print("Please ensure the dataset is in the correct location.")
        return
    
    # Create trainer and run pipeline immediately
    trainer = YOLOv8L90AccuracyTrainer(dataset_path)
    trainer.run_complete_training_pipeline()

if __name__ == "__main__":
    main()

