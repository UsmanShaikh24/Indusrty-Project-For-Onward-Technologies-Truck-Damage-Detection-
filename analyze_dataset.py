import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import yaml
from pathlib import Path
import json

class DatasetAnalyzer:
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.data_yaml = self.dataset_path / 'data.yaml'
        self.class_names = []
        self.class_counts = defaultdict(int)
        self.image_sizes = []
        self.annotation_quality = defaultdict(list)
        
    def load_dataset_info(self):
        """Load dataset configuration and class names"""
        print("🔍 Loading dataset information...")
        
        if self.data_yaml.exists():
            with open(self.data_yaml, 'r') as f:
                data = yaml.safe_load(f)
                self.class_names = data.get('names', [])
                print(f"✅ Found {len(self.class_names)} classes: {self.class_names}")
        else:
            print("⚠️ No data.yaml found, using default class names")
            self.class_names = ['Bonnet', 'Bumper', 'Dickey', 'Door', 'Fender', 'Light', 'Windshield']
        
        return self.class_names
    
    def analyze_class_distribution(self):
        """Analyze class distribution across train/val/test splits"""
        print("\n📊 Analyzing class distribution...")
        
        splits = ['train', 'valid', 'test']
        split_stats = {}
        
        for split in splits:
            labels_dir = self.dataset_path / split / 'labels'
            images_dir = self.dataset_path / split / 'images'
            
            if not labels_dir.exists():
                print(f"⚠️ {split} labels directory not found")
                continue
                
            split_counts = defaultdict(int)
            total_images = 0
            total_annotations = 0
            
            # Count annotations per class
            for label_file in labels_dir.glob('*.txt'):
                total_images += 1
                try:
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                if class_id < len(self.class_names):
                                    class_name = self.class_names[class_id]
                                    split_counts[class_name] += 1
                                    total_annotations += 1
                except Exception as e:
                    print(f"⚠️ Error reading {label_file}: {e}")
            
            split_stats[split] = {
                'class_counts': dict(split_counts),
                'total_images': total_images,
                'total_annotations': total_annotations,
                'avg_annotations_per_image': total_annotations / total_images if total_images > 0 else 0
            }
            
            print(f"\n📁 {split.upper()} Split:")
            print(f"   Images: {total_images}")
            print(f"   Total annotations: {total_annotations}")
            print(f"   Avg annotations per image: {total_annotations / total_images:.2f}")
            
            for class_name, count in split_counts.items():
                print(f"   {class_name}: {count} annotations")
        
        return split_stats
    
    def analyze_image_quality(self):
        """Analyze image quality metrics"""
        print("\n🖼️ Analyzing image quality...")
        
        splits = ['train', 'valid', 'test']
        quality_stats = {}
        
        for split in splits:
            images_dir = self.dataset_path / split / 'images'
            if not images_dir.exists():
                continue
                
            split_quality = {
                'resolutions': [],
                'brightness': [],
                'contrast': [],
                'blur_scores': []
            }
            
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            print(f"📁 Analyzing {len(image_files)} images in {split} split...")
            
            for i, img_path in enumerate(image_files[:100]):  # Sample first 100 images
                try:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        # Resolution
                        height, width = img.shape[:2]
                        split_quality['resolutions'].append((width, height))
                        
                        # Brightness (mean pixel value)
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        brightness = np.mean(gray)
                        split_quality['brightness'].append(brightness)
                        
                        # Contrast (standard deviation)
                        contrast = np.std(gray)
                        split_quality['contrast'].append(contrast)
                        
                        # Blur detection (Laplacian variance)
                        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
                        split_quality['blur_scores'].append(blur_score)
                        
                except Exception as e:
                    if i < 10:  # Only show first few errors
                        print(f"⚠️ Error processing {img_path.name}: {e}")
            
            quality_stats[split] = split_quality
            
            if split_quality['resolutions']:
                print(f"   Resolution range: {min(split_quality['resolutions'])} to {max(split_quality['resolutions'])}")
                print(f"   Avg brightness: {np.mean(split_quality['brightness']):.1f}")
                print(f"   Avg contrast: {np.mean(split_quality['contrast']):.1f}")
                print(f"   Avg blur score: {np.mean(split_quality['blur_scores']):.1f}")
        
        return quality_stats
    
    def analyze_annotation_quality(self):
        """Analyze annotation quality and consistency"""
        print("\n✏️ Analyzing annotation quality...")
        
        splits = ['train', 'valid', 'test']
        annotation_stats = {}
        
        for split in splits:
            labels_dir = self.dataset_path / split / 'labels'
            if not labels_dir.exists():
                continue
                
            split_stats = {
                'box_sizes': defaultdict(list),
                'box_positions': defaultdict(list),
                'confidence_issues': 0,
                'overlap_issues': 0
            }
            
            label_files = list(labels_dir.glob('*.txt'))
            print(f"📁 Analyzing {len(label_files)} annotation files in {split} split...")
            
            for label_file in label_files[:50]:  # Sample first 50 files
                try:
                    with open(label_file, 'r') as f:
                        annotations = []
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                x_center, y_center, width, height = map(float, parts[1:5])
                                
                                if class_id < len(self.class_names):
                                    class_name = self.class_names[class_id]
                                    annotations.append({
                                        'class': class_name,
                                        'x_center': x_center,
                                        'y_center': y_center,
                                        'width': width,
                                        'height': height
                                    })
                        
                        # Analyze box characteristics
                        for ann in annotations:
                            class_name = ann['class']
                            split_stats['box_sizes'][class_name].append((ann['width'], ann['height']))
                            split_stats['box_positions'][class_name].append((ann['x_center'], ann['y_center']))
                        
                        # Check for potential issues
                        if len(annotations) > 1:
                            # Check for overlapping boxes
                            for i in range(len(annotations)):
                                for j in range(i+1, len(annotations)):
                                    if self._check_overlap(annotations[i], annotations[j]):
                                        split_stats['overlap_issues'] += 1
                                        
                except Exception as e:
                    print(f"⚠️ Error reading {label_file}: {e}")
            
            annotation_stats[split] = split_stats
            
            # Print summary
            print(f"   Box size analysis:")
            for class_name, sizes in split_stats['box_sizes'].items():
                if sizes:
                    avg_width = np.mean([w for w, h in sizes])
                    avg_height = np.mean([h for w, h in sizes])
                    print(f"     {class_name}: avg {avg_width:.3f} x {avg_height:.3f}")
            
            print(f"   Potential issues: {split_stats['overlap_issues']} overlapping boxes")
        
        return annotation_stats
    
    def _check_overlap(self, box1, box2, threshold=0.3):
        """Check if two boxes overlap significantly"""
        # Convert normalized coordinates to absolute
        x1, y1, w1, h1 = box1['x_center'], box1['y_center'], box1['width'], box1['height']
        x2, y2, w2, h2 = box2['x_center'], box2['y_center'], box2['width'], box2['height']
        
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
    
    def generate_report(self, split_stats, quality_stats, annotation_stats):
        """Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("📋 DATASET ANALYSIS REPORT")
        print("="*80)
        
        # Overall statistics
        total_images = sum(stats['total_images'] for stats in split_stats.values())
        total_annotations = sum(stats['total_annotations'] for stats in split_stats.values())
        
        print(f"\n📊 OVERALL DATASET STATISTICS:")
        print(f"   Total images: {total_images}")
        print(f"   Total annotations: {total_annotations}")
        print(f"   Average annotations per image: {total_annotations/total_images:.2f}")
        
        # Class distribution analysis
        print(f"\n🏷️ CLASS DISTRIBUTION ANALYSIS:")
        all_class_counts = defaultdict(int)
        for split, stats in split_stats.items():
            for class_name, count in stats['class_counts'].items():
                all_class_counts[class_name] += count
        
        # Sort by count
        sorted_classes = sorted(all_class_counts.items(), key=lambda x: x[1], reverse=True)
        
        for class_name, count in sorted_classes:
            percentage = (count / total_annotations) * 100
            print(f"   {class_name}: {count} annotations ({percentage:.1f}%)")
        
        # Identify class imbalance
        max_count = max(all_class_counts.values())
        min_count = min(all_class_counts.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"\n⚖️ CLASS IMBALANCE ANALYSIS:")
        print(f"   Most frequent class: {max(all_class_counts.items(), key=lambda x: x[1])[0]} ({max_count} annotations)")
        print(f"   Least frequent class: {min(all_class_counts.items(), key=lambda x: x[1])[0]} ({min_count} annotations)")
        print(f"   Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 5:
            print(f"   ⚠️ HIGH CLASS IMBALANCE DETECTED! This will hurt model performance.")
        elif imbalance_ratio > 3:
            print(f"   ⚠️ MODERATE CLASS IMBALANCE DETECTED. Consider data augmentation.")
        else:
            print(f"   ✅ Class distribution is relatively balanced.")
        
        # Quality issues
        print(f"\n🖼️ IMAGE QUALITY ANALYSIS:")
        for split, quality in quality_stats.items():
            if quality['resolutions']:
                print(f"   {split.upper()}:")
                resolutions = quality['resolutions']
                widths, heights = zip(*resolutions)
                print(f"     Resolution: {min(widths)}x{min(heights)} to {max(widths)}x{max(heights)}")
                
                blur_scores = quality['blur_scores']
                if blur_scores:
                    avg_blur = np.mean(blur_scores)
                    if avg_blur < 100:
                        print(f"     ⚠️ LOW IMAGE QUALITY: Average blur score {avg_blur:.1f} (should be >100)")
                    else:
                        print(f"     ✅ Good image quality: Average blur score {avg_blur:.1f}")
        
        # Annotation issues
        print(f"\n✏️ ANNOTATION QUALITY ANALYSIS:")
        total_overlap_issues = sum(stats['overlap_issues'] for stats in annotation_stats.values())
        if total_overlap_issues > 0:
            print(f"   ⚠️ Found {total_overlap_issues} potential overlapping annotations")
            print(f"   This can cause training confusion and lower accuracy")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        
        # Class imbalance
        if imbalance_ratio > 3:
            print(f"   1. 🔄 DATA AUGMENTATION: Increase samples for underrepresented classes")
            print(f"      - Focus on: {[name for name, count in sorted_classes if count < total_annotations/len(self.class_names)/2]}")
        
        # Quality issues
        low_quality_splits = [split for split, quality in quality_stats.items() 
                            if quality['blur_scores'] and np.mean(quality['blur_scores']) < 100]
        if low_quality_splits:
            print(f"   2. 🖼️ IMAGE QUALITY: Improve image quality in {', '.join(low_quality_splits)} splits")
        
        # Annotation issues
        if total_overlap_issues > 0:
            print(f"   3. ✏️ ANNOTATION CLEANUP: Review and fix overlapping annotations")
        
        print(f"   4. 🎯 TARGET IMPROVEMENT: Current mAP50: 47.37% → Target: 90%")
        print(f"      - Focus on improving: Dickey (10.5%), Door (26.9%), Fender (27.7%)")
        
        return {
            'total_images': total_images,
            'total_annotations': total_annotations,
            'class_distribution': dict(all_class_counts),
            'imbalance_ratio': imbalance_ratio,
            'quality_issues': low_quality_splits,
            'annotation_issues': total_overlap_issues
        }

def main():
    print("🚛 TRUCK DAMAGE DETECTION DATASET ANALYSIS")
    print("="*60)
    
    dataset_path = "Car Damage Detection.v4i.yolov8"
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory '{dataset_path}' not found!")
        return
    
    analyzer = DatasetAnalyzer(dataset_path)
    
    # Load dataset info
    class_names = analyzer.load_dataset_info()
    
    # Run analysis
    split_stats = analyzer.analyze_class_distribution()
    quality_stats = analyzer.analyze_image_quality()
    annotation_stats = analyzer.analyze_annotation_quality()
    
    # Generate comprehensive report
    report = analyzer.generate_report(split_stats, quality_stats, annotation_stats)
    
    # Save report to file
    report_file = "dataset_analysis_report.txt"
    with open(report_file, 'w') as f:
        f.write("TRUCK DAMAGE DETECTION DATASET ANALYSIS REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Total Images: {report['total_images']}\n")
        f.write(f"Total Annotations: {report['total_annotations']}\n")
        f.write(f"Class Imbalance Ratio: {report['imbalance_ratio']:.2f}:1\n")
        f.write(f"Quality Issues: {len(report['quality_issues'])}\n")
        f.write(f"Annotation Issues: {report['annotation_issues']}\n")
    
    print(f"\n📄 Detailed report saved to: {report_file}")
    print("\n✅ Dataset analysis complete!")

if __name__ == "__main__":
    main()

