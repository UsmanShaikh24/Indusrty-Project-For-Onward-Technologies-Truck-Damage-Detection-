#!/usr/bin/env python3
"""
🚛 YOLOv8L Training Script for 90% Accuracy
Truck Damage Detection System

This script addresses all identified dataset issues:
- Fixes overlapping annotations
- Implements advanced data augmentation
- Uses YOLOv8L architecture
- Optimizes hyperparameters for maximum performance
"""

import os
import shutil
import yaml
import random
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import torch
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class YOLOv8L90AccuracyTrainer:
    def __init__(self, dataset_path="Car Damage Detection.v4i.yolov8"):
        self.dataset_path = Path(dataset_path)
        self.backup_path = Path("dataset_backup")
        self.enhanced_dataset_path = Path("enhanced_dataset")
        self.class_names = ['Bonnet', 'Bumper', 'Dickey', 'Door', 'Fender', 'Light', 'Windshield']
        
        # Training configuration for 90% accuracy
        self.training_config = {
            'model': 'yolov8l.pt',  # Large model for maximum accuracy
            'epochs': 300,  # More epochs for convergence
            'batch_size': 16,  # Optimal batch size for YOLOv8L
            'imgsz': 832,  # Higher resolution for better accuracy
            'patience': 50,  # Early stopping patience
            'save_period': 25,  # Save every 25 epochs
            'device': 'auto',  # Use best available device
            'workers': 4,  # Data loading workers
            'project': 'yolov8l_90_accuracy',
            'name': f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        }
        
        # Advanced augmentation parameters
        self.augmentation_config = {
            'hsv_h': 0.015,  # HSV-Hue augmentation
            'hsv_s': 0.7,    # HSV-Saturation augmentation
            'hsv_v': 0.4,    # HSV-Value augmentation
            'degrees': 10.0,  # Rotation augmentation
            'translate': 0.1, # Translation augmentation
            'scale': 0.5,    # Scale augmentation
            'shear': 2.0,    # Shear augmentation
            'perspective': 0.0, # Perspective augmentation
            'flipud': 0.5,   # Vertical flip probability
            'fliplr': 0.5,   # Horizontal flip probability
            'mosaic': 1.0,   # Mosaic augmentation probability
            'mixup': 0.1,    # Mixup augmentation probability
            'copy_paste': 0.1, # Copy-paste augmentation probability
        }
        
    def backup_dataset(self):
        """Create backup of original dataset"""
        logger.info("📦 Creating dataset backup...")
        
        if self.backup_path.exists():
            shutil.rmtree(self.backup_path)
        
        shutil.copytree(self.dataset_path, self.backup_path)
        logger.info(f"✅ Dataset backed up to {self.backup_path}")
        
    def fix_overlapping_annotations(self):
        """Fix overlapping annotations that cause training confusion"""
        logger.info("🔧 Fixing overlapping annotations...")
        
        splits = ['train', 'valid', 'test']
        total_fixed = 0
        
        for split in splits:
            labels_dir = self.dataset_path / split / 'labels'
            if not labels_dir.exists():
                continue
                
            logger.info(f"Processing {split} split...")
            fixed_count = 0
            
            for label_file in labels_dir.glob('*.txt'):
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    if len(lines) <= 1:
                        continue
                    
                    # Parse annotations
                    annotations = []
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center, y_center, width, height = map(float, parts[1:5])
                            annotations.append({
                                'line': line.strip(),
                                'class_id': class_id,
                                'x_center': x_center,
                                'y_center': y_center,
                                'width': width,
                                'height': height
                            })
                    
                    # Remove overlapping annotations (keep the one with larger area)
                    filtered_annotations = []
                    for i, ann1 in enumerate(annotations):
                        keep = True
                        area1 = ann1['width'] * ann1['height']
                        
                        for j, ann2 in enumerate(annotations):
                            if i != j and self._check_overlap(ann1, ann2):
                                area2 = ann2['width'] * ann2['height']
                                if area2 > area1:
                                    keep = False
                                    break
                        
                        if keep:
                            filtered_annotations.append(ann1)
                    
                    # Write back filtered annotations
                    if len(filtered_annotations) != len(annotations):
                        with open(label_file, 'w') as f:
                            for ann in filtered_annotations:
                                f.write(ann['line'] + '\n')
                        fixed_count += (len(annotations) - len(filtered_annotations))
                        
                except Exception as e:
                    logger.warning(f"Error processing {label_file}: {e}")
            
            total_fixed += fixed_count
            logger.info(f"Fixed {fixed_count} overlapping annotations in {split}")
        
        logger.info(f"✅ Total overlapping annotations fixed: {total_fixed}")
        return total_fixed
        
    def _check_overlap(self, ann1, ann2, threshold=0.3):
        """Check if two annotations overlap significantly"""
        x1, y1, w1, h1 = ann1['x_center'], ann1['y_center'], ann1['width'], ann1['height']
        x2, y2, w2, h2 = ann2['x_center'], ann2['y_center'], ann2['width'], ann2['height']
        
        # Calculate intersection
        x_left = max(x1 - w1/2, x2 - w2/2)
        y_top = max(y1 - h1/2, y2 - h2/2)
        x_right = min(x1 + w1/2, x2 + w2/2)
        y_bottom = min(y1 + h1/2, y2 + h2/2)
        
        if x_right < x_left or y_bottom < y_top:
            return False
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        iou = intersection / union if union > 0 else 0
        return iou > threshold
        
    def enhance_dataset_with_augmentation(self):
        """Enhance dataset with advanced augmentation for underrepresented classes"""
        logger.info("🔄 Enhancing dataset with advanced augmentation...")
        
        # Create enhanced dataset directory
        if self.enhanced_dataset_path.exists():
            shutil.rmtree(self.enhanced_dataset_path)
        
        shutil.copytree(self.dataset_path, self.enhanced_dataset_path)
        
        # Analyze current class distribution
        class_counts = self._analyze_class_distribution()
        
        # Target counts for balanced dataset
        target_count = max(class_counts.values())
        logger.info(f"Target count per class: {target_count}")
        
        # Augment underrepresented classes
        for class_name, current_count in class_counts.items():
            if current_count < target_count * 0.8:  # If class has <80% of target
                needed = int(target_count - current_count)
                logger.info(f"Augmenting {class_name}: {current_count} → {target_count} (+{needed})")
                self._augment_class(class_name, needed)
        
        logger.info("✅ Dataset enhancement complete!")
        
    def _analyze_class_distribution(self):
        """Analyze current class distribution"""
        class_counts = {name: 0 for name in self.class_names}
        
        splits = ['train', 'valid', 'test']
        for split in splits:
            labels_dir = self.enhanced_dataset_path / split / 'labels'
            if not labels_dir.exists():
                continue
                
            for label_file in labels_dir.glob('*.txt'):
                try:
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                if class_id < len(self.class_names):
                                    class_counts[self.class_names[class_id]] += 1
                except:
                    continue
        
        return class_counts
        
    def _augment_class(self, class_name, needed_count):
        """Augment specific class with synthetic data"""
        # Find images containing this class
        class_id = self.class_names.index(class_name)
        source_images = []
        
        splits = ['train', 'valid']
        for split in splits:
            labels_dir = self.enhanced_dataset_path / split / 'labels'
            images_dir = self.enhanced_dataset_path / split / 'images'
            
            if not labels_dir.exists():
                continue
                
            for label_file in labels_dir.glob('*.txt'):
                try:
                    with open(label_file, 'r') as f:
                        has_class = False
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5 and int(parts[0]) == class_id:
                                has_class = True
                                break
                        
                        if has_class:
                            image_name = label_file.stem + '.jpg'
                            image_path = images_dir / image_name
                            if image_path.exists():
                                source_images.append((image_path, label_file))
                except:
                    continue
        
        if not source_images:
            logger.warning(f"No source images found for class {class_name}")
            return
        
        # Create augmented samples
        created_count = 0
        for i in range(min(needed_count, len(source_images) * 3)):  # Max 3x augmentation per image
            if created_count >= needed_count:
                break
                
            # Select random source
            source_img_path, source_label_path = random.choice(source_images)
            
            # Create augmented version
            if self._create_augmented_sample(source_img_path, source_label_path, class_id, i):
                created_count += 1
        
        logger.info(f"Created {created_count} augmented samples for {class_name}")
        
    def _create_augmented_sample(self, img_path, label_path, class_id, index):
        """Create a single augmented sample"""
        try:
            # Read image and annotations
            img = cv2.imread(str(img_path))
            if img is None:
                return False
                
            with open(label_path, 'r') as f:
                annotations = []
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        annotations.append({
                            'class_id': int(parts[0]),
                            'x_center': float(parts[1]),
                            'y_center': float(parts[2]),
                            'width': float(parts[3]),
                            'height': float(parts[4])
                        })
            
            # Apply augmentation
            aug_img, aug_annotations = self._apply_augmentation(img, annotations)
            
            # Save augmented sample
            aug_name = f"{img_path.stem}_aug_{index}"
            aug_img_path = img_path.parent / f"{aug_name}.jpg"
            aug_label_path = label_path.parent / f"{aug_name}.txt"
            
            cv2.imwrite(str(aug_img_path), aug_img)
            
            with open(aug_label_path, 'w') as f:
                for ann in aug_annotations:
                    f.write(f"{ann['class_id']} {ann['x_center']:.6f} {ann['y_center']:.6f} {ann['width']:.6f} {ann['height']:.6f}\n")
            
            return True
            
        except Exception as e:
            logger.warning(f"Error creating augmented sample: {e}")
            return False
            
    def _apply_augmentation(self, img, annotations):
        """Apply advanced augmentation to image and annotations"""
        height, width = img.shape[:2]
        
        # Random transformations
        angle = random.uniform(-15, 15)  # Rotation
        scale = random.uniform(0.8, 1.2)  # Scaling
        tx = random.uniform(-0.1, 0.1) * width  # Translation X
        ty = random.uniform(-0.1, 0.1) * height  # Translation Y
        
        # Create transformation matrix
        center = (width // 2, height // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        
        # Apply transformation to image
        aug_img = cv2.warpAffine(img, M, (width, height))
        
        # Apply transformation to annotations
        aug_annotations = []
        for ann in annotations:
            # Convert normalized to absolute coordinates
            x_abs = ann['x_center'] * width
            y_abs = ann['y_center'] * height
            w_abs = ann['width'] * width
            h_abs = ann['height'] * height
            
            # Transform bounding box corners
            corners = np.array([
                [x_abs - w_abs/2, y_abs - h_abs/2],
                [x_abs + w_abs/2, y_abs - h_abs/2],
                [x_abs + w_abs/2, y_abs + h_abs/2],
                [x_abs - w_abs/2, y_abs + h_abs/2]
            ], dtype=np.float32)
            
            # Apply transformation
            transformed_corners = cv2.transform(corners.reshape(1, -1, 2), M).reshape(-1, 2)
            
            # Calculate new bounding box
            x_min, y_min = transformed_corners.min(axis=0)
            x_max, y_max = transformed_corners.max(axis=0)
            
            # Convert back to normalized coordinates
            new_x_center = (x_min + x_max) / 2 / width
            new_y_center = (y_min + y_max) / 2 / height
            new_width = (x_max - x_min) / width
            new_height = (y_max - y_min) / height
            
            # Ensure coordinates are within bounds
            new_x_center = np.clip(new_x_center, 0, 1)
            new_y_center = np.clip(new_y_center, 0, 1)
            new_width = np.clip(new_width, 0.01, 1)
            new_height = np.clip(new_height, 0.01, 1)
            
            aug_annotations.append({
                'class_id': ann['class_id'],
                'x_center': new_x_center,
                'y_center': new_y_center,
                'width': new_width,
                'height': new_height
            })
        
        return aug_img, aug_annotations
        
    def create_enhanced_data_yaml(self):
        """Create enhanced data.yaml with optimized configuration"""
        logger.info("📝 Creating enhanced data.yaml...")
        
        data_yaml = {
            'path': str(self.enhanced_dataset_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': len(self.class_names),
            'names': self.class_names
        }
        
        yaml_path = self.enhanced_dataset_path / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)
        
        logger.info(f"✅ Enhanced data.yaml created at {yaml_path}")
        return yaml_path
        
    def train_yolov8l(self, data_yaml_path):
        """Train YOLOv8L model with optimized parameters"""
        logger.info("🚀 Starting YOLOv8L training for 90% accuracy...")
        
        # Load YOLOv8L model
        model = YOLO(self.training_config['model'])
        
        # Training arguments
        train_args = {
            'data': str(data_yaml_path),
            'epochs': self.training_config['epochs'],
            'batch': self.training_config['batch_size'],
            'imgsz': self.training_config['imgsz'],
            'patience': self.training_config['patience'],
            'save_period': self.training_config['save_period'],
            'device': self.training_config['device'],
            'workers': self.training_config['workers'],
            'project': self.training_config['project'],
            'name': self.training_config['name'],
            
            # Advanced augmentation
            'hsv_h': self.augmentation_config['hsv_h'],
            'hsv_s': self.augmentation_config['hsv_s'],
            'hsv_v': self.augmentation_config['hsv_v'],
            'degrees': self.augmentation_config['degrees'],
            'translate': self.augmentation_config['translate'],
            'scale': self.augmentation_config['scale'],
            'shear': self.augmentation_config['shear'],
            'perspective': self.augmentation_config['perspective'],
            'flipud': self.augmentation_config['flipud'],
            'fliplr': self.augmentation_config['fliplr'],
            'mosaic': self.augmentation_config['mosaic'],
            'mixup': self.augmentation_config['mixup'],
            'copy_paste': self.augmentation_config['copy_paste'],
            
            # Optimization parameters
            'lr0': 0.01,  # Initial learning rate
            'lrf': 0.01,  # Final learning rate factor
            'momentum': 0.937,  # SGD momentum
            'weight_decay': 0.0005,  # Weight decay
            'warmup_epochs': 3,  # Warmup epochs
            'warmup_momentum': 0.8,  # Warmup momentum
            'warmup_bias_lr': 0.1,  # Warmup bias learning rate
            'box': 7.5,  # Box loss gain
            'cls': 0.5,  # Classification loss gain
            'dfl': 1.5,  # DFL loss gain
            'pose': 12.0,  # Pose loss gain
            'kobj': 2.0,  # Keypoint obj loss gain
            'label_smoothing': 0.0,  # Label smoothing epsilon
            'nbs': 64,  # Nominal batch size
            'overlap_mask': True,  # Masks should overlap during training
            'mask_ratio': 4,  # Mask downsample ratio
            'dropout': 0.0,  # Use dropout regularization
        }
        
        logger.info("Training configuration:")
        for key, value in train_args.items():
            logger.info(f"  {key}: {value}")
        
        # Start training
        try:
            results = model.train(**train_args)
            logger.info("✅ Training completed successfully!")
            
            # Validate the trained model
            logger.info("🔍 Validating trained model...")
            metrics = model.val(data=str(data_yaml_path))
            
            # Print results
            logger.info("📊 Training Results:")
            logger.info(f"  mAP50: {metrics.box.map50:.4f}")
            logger.info(f"  mAP50-95: {metrics.box.map:.4f}")
            logger.info(f"  Precision: {metrics.box.precision:.4f}")
            logger.info(f"  Recall: {metrics.box.recall:.4f}")
            
            return results, metrics
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}")
            return None, None
            
    def run_complete_training_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("🚛 Starting complete YOLOv8L training pipeline for 90% accuracy!")
        logger.info("="*80)
        
        try:
            # Step 1: Backup dataset
            self.backup_dataset()
            
            # Step 2: Fix overlapping annotations
            fixed_count = self.fix_overlapping_annotations()
            logger.info(f"Fixed {fixed_count} overlapping annotations")
            
            # Step 3: Enhance dataset with augmentation
            self.enhance_dataset_with_augmentation()
            
            # Step 4: Create enhanced data.yaml
            data_yaml_path = self.create_enhanced_data_yaml()
            
            # Step 5: Train YOLOv8L model
            results, metrics = self.train_yolov8l(data_yaml_path)
            
            if results and metrics:
                logger.info("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
                logger.info("="*80)
                logger.info("📊 FINAL MODEL PERFORMANCE:")
                logger.info(f"  🎯 mAP50: {metrics.box.map50:.4f}")
                logger.info(f"  🎯 mAP50-95: {metrics.box.map:.4f}")
                logger.info(f"  📊 Precision: {metrics.box.precision:.4f}")
                logger.info(f"  📊 Recall: {metrics.box.recall:.4f}")
                
                # Check if we reached 90% accuracy
                if metrics.box.map50 >= 0.90:
                    logger.info("🎉🎉🎉 TARGET 90% ACCURACY ACHIEVED! 🎉🎉🎉")
                else:
                    logger.info(f"📈 Good progress! Current: {metrics.box.map50:.1%}, Target: 90%")
                    logger.info("💡 Consider additional training epochs or data enhancement")
                
                logger.info(f"\n📁 Model saved in: {self.training_config['project']}/{self.training_config['name']}")
                logger.info(f"📁 Enhanced dataset: {self.enhanced_dataset_path}")
                logger.info(f"📁 Original backup: {self.backup_path}")
                
            else:
                logger.error("❌ Training pipeline failed!")
                
        except Exception as e:
            logger.error(f"❌ Pipeline error: {e}")
            logger.info("💡 Check the logs above for specific issues")

def main():
    """Main function"""
    print("🚛 YOLOv8L Training Script for 90% Accuracy")
    print("="*60)
    print("This script will:")
    print("1. Fix overlapping annotations")
    print("2. Enhance dataset with augmentation")
    print("3. Train YOLOv8L model with optimized parameters")
    print("4. Target: 90% mAP50 accuracy")
    print("="*60)
    
    # Check if dataset exists
    dataset_path = "Car Damage Detection.v4i.yolov8"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory '{dataset_path}' not found!")
        print("Please ensure the dataset is in the correct location.")
        return
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not available, training on CPU (will be slower)")
    
    # Create trainer and run pipeline
    trainer = YOLOv8L90AccuracyTrainer(dataset_path)
    
    # Ask for confirmation
    response = input("\n🚀 Start the training pipeline? (y/N): ").strip().lower()
    if response in ['y', 'yes']:
        trainer.run_complete_training_pipeline()
    else:
        print("Training cancelled.")

if __name__ == "__main__":
    main()

