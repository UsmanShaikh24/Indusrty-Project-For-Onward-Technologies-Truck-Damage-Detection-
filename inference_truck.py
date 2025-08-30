import os
import sys
import glob
from ultralytics import YOLO
from PIL import Image
from model_validator import ModelValidator

# Path to the trained model
MODEL_PATH = 'best.pt'

# Output directory for annotated images
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def filter_boxes_by_highest_confidence(boxes):
    """
    Filter YOLO bounding boxes to keep only the highest confidence detection for each class.
    Returns filtered boxes object with only one box per class (highest confidence).
    """
    class_boxes = {}
    
    for i, box in enumerate(boxes):
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        
        # If this class hasn't been seen yet, or if this box has higher confidence
        if cls not in class_boxes or conf > class_boxes[cls]['confidence']:
            class_boxes[cls] = {
                'index': i,
                'confidence': conf,
                'box': box
            }
    
    # Create new filtered boxes object
    from ultralytics.engine.results import Boxes
    import torch
    
    # Get the indices of boxes to keep
    keep_indices = [class_boxes[cls]['index'] for cls in class_boxes.keys()]
    
    if not keep_indices:
        return boxes  # Return original if no filtering needed
    
    # Create new boxes object with only the filtered boxes
    filtered_boxes = Boxes(
        torch.stack([boxes.data[i] for i in keep_indices]),
        boxes.orig_shape
    )
    
    return filtered_boxes

# Helper: get image paths from input (file or folder)
def get_image_paths(input_path):
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
        image_paths = []
        for ext in exts:
            image_paths.extend(glob.glob(os.path.join(input_path, ext)))
        return image_paths
    else:
        print(f"Input path {input_path} does not exist.")
        sys.exit(1)

# Main inference function
def run_inference(input_path):
    # Validate model before loading
    print("Validating model...")
    validator = ModelValidator(MODEL_PATH)
    passed, summary = validator.run_full_validation()
    
    if not passed:
        print("❌ Model validation failed!")
        print(validator.get_validation_report())
        return
    
    print("✅ Model validation successful!")
    print(validator.get_validation_report())
    
    # Load model
    try:
        model = YOLO(MODEL_PATH)
        print(f"Model loaded successfully. Classes: {list(model.names.values())}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Get image paths
    image_paths = get_image_paths(input_path)
    if not image_paths:
        print(f"No images found in {input_path}")
        return
    
    for img_path in image_paths:
        print(f"\nProcessing: {img_path}")
        results = model(img_path)
        
        # Filter bounding boxes to keep only highest confidence per class BEFORE saving image
        filtered_boxes = filter_boxes_by_highest_confidence(results[0].boxes)
        
        # Create filtered results for image saving
        filtered_results = results[0]
        filtered_results.boxes = filtered_boxes
        
        # Save annotated image with filtered boxes
        base = os.path.basename(img_path)
        out_path = os.path.join(OUTPUT_DIR, base)
        filtered_results.save(filename=out_path)
        print(f"Annotated image saved to: {out_path}")
        # Print prediction details (filtered to show only highest confidence per class)
        class_predictions = {}
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]
            
            # Keep only the highest confidence prediction for each class
            if cls not in class_predictions or conf > class_predictions[cls]['confidence']:
                class_predictions[cls] = {
                    'class': cls,
                    'confidence': conf,
                    'bbox': xyxy
                }
        
        # Print filtered predictions (one per class with highest confidence)
        print(f"  Found {len(class_predictions)} unique damage classes:")
        for cls, pred in class_predictions.items():
            class_name = model.names.get(cls, f"Class {cls}")
            print(f"    {class_name}: Confidence {pred['confidence']:.2f}, BBox {pred['bbox']}")

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ['--help', '-h', 'help']:
        print("Usage: python inference_truck.py <image_or_folder_path>")
        print("\nOptions:")
        print("  <image_or_folder_path>  Path to image file or folder containing images")
        print("  --help, -h              Show this help message")
        print("\nExamples:")
        print("  python inference_truck.py image.jpg")
        print("  python inference_truck.py ./images/")
        print("  python inference_truck.py C:\\path\\to\\images\\")
        sys.exit(1)
    
    input_path = sys.argv[1]
    run_inference(input_path) 