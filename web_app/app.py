import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, session
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from fpdf import FPDF
from datetime import datetime
import sys
sys.path.append('..')  # Add parent directory to path for model_validator
from model_validator import ModelValidator

UPLOAD_FOLDER = 'static/uploads/'
REPORT_FOLDER = 'static/reports/'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
MODEL_PATH = '../best.pt'  # Adjust if needed

# Class names from data.yaml
CLASS_NAMES = ['Bonnet', 'Bumper', 'Dickey', 'Door', 'Fender', 'Light', 'Windshield']

app = Flask(__name__)
app.secret_key = 'change_this_to_a_random_secret_key'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# Load YOLO model once with validation
def load_model():
    try:
        # Validate model before loading
        validator = ModelValidator(MODEL_PATH)
        passed, summary = validator.run_full_validation()
        
        if not passed:
            app.logger.error("Model validation failed!")
            app.logger.error(validator.get_validation_report())
            return None
        
        app.logger.info("Model validation successful!")
        model = YOLO(MODEL_PATH)
        app.logger.info(f"Model loaded successfully. Classes: {list(model.names.values())}")
        return model
    except Exception as e:
        app.logger.error(f"Error loading model: {e}")
        return None

model = load_model()
if model is None:
    app.logger.error("Failed to load model. Web app may not function properly.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_severity_and_description(cls, conf, bbox, image_shape):
    x1, y1, x2, y2 = bbox
    box_area = max(1, (x2 - x1) * (y2 - y1))
    img_area = image_shape[0] * image_shape[1]
    rel_area = box_area / img_area if img_area > 0 else 0
    if rel_area > 0.25 or conf > 0.85:
        severity = 'Severe'
    elif rel_area > 0.10 or conf > 0.65:
        severity = 'Moderate'
    else:
        severity = 'Minor'
    part = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else f'Class {cls}'
    description = f"{severity} damage detected on {part} (confidence: {conf:.2f})."
    return severity, description, part

def filter_predictions_by_highest_confidence(predictions):
    """
    Filter predictions to keep only the highest confidence detection for each class.
    Returns a list with one prediction per class (the one with highest confidence).
    """
    class_predictions = {}
    
    for pred in predictions:
        cls = pred['class']
        conf = pred['confidence']
        
        # If this class hasn't been seen yet, or if this prediction has higher confidence
        if cls not in class_predictions or conf > class_predictions[cls]['confidence']:
            class_predictions[cls] = pred
    
    # Return list of highest confidence predictions per class
    return list(class_predictions.values())

def filter_boxes_by_highest_confidence(boxes):
    """
    Filter YOLO bounding boxes to keep only the highest confidence detection for each class.
    Returns filtered boxes object with only one box per class (highest confidence).
    """
    try:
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
        
        # Get the indices of boxes to keep
        keep_indices = [class_boxes[cls]['index'] for cls in class_boxes.keys()]
        
        if not keep_indices:
            return boxes  # Return original if no filtering needed
        
        # Create new boxes object with only the filtered boxes
        from ultralytics.engine.results import Boxes
        import torch
        
        filtered_boxes = Boxes(
            torch.stack([boxes.data[i] for i in keep_indices]),
            boxes.orig_shape
        )
        
        return filtered_boxes
        
    except Exception as e:
        print(f"Warning: Error filtering boxes: {e}. Returning original boxes.")
        return boxes  # Return original boxes if filtering fails

def generate_pdf_report(original_img_path, annotated_img_path, predictions, original_filename):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Truck Damage Detection Report', ln=1, align='C')
    pdf.set_font('Arial', '', 12)
    pdf.cell(0, 10, f'Report generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=1)
    pdf.cell(0, 10, f'Original Image: {original_filename}', ln=1)
    pdf.ln(4)
    # Images
    if os.path.exists(original_img_path):
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 8, 'Original Image:', ln=1)
        pdf.image(original_img_path, w=90)
        pdf.ln(2)
    if os.path.exists(annotated_img_path):
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 8, 'Annotated Image:', ln=1)
        pdf.image(annotated_img_path, w=90)
        pdf.ln(2)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Detected Damages:', ln=1)
    pdf.set_font('Arial', '', 11)
    if not predictions:
        pdf.cell(0, 8, 'No damage detected.', ln=1)
    else:
        for i, pred in enumerate(predictions, 1):
            pdf.cell(0, 8, f"{i}. Part: {pred['part']}, Severity: {pred['severity']}, Confidence: {pred['confidence']:.2f}", ln=1)
            pdf.multi_cell(0, 8, f"   Description: {pred['description']}")
    # Save PDF
    report_filename = f"report_{uuid.uuid4().hex}.pdf"
    report_path = os.path.join(REPORT_FOLDER, report_filename)
    pdf.output(report_path)
    return report_filename

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            session['results_list'] = None
            session['error'] = 'No file part'
            return redirect(url_for('index'))
        files = request.files.getlist('file')
        if not files or all(f.filename == '' for f in files):
            session['results_list'] = None
            session['error'] = 'No selected file'
            return redirect(url_for('index'))
        results_list = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                unique_id = str(uuid.uuid4())
                input_filename = f"{unique_id}_{filename}"
                input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
                file.save(input_path)
                
                # Check if model is loaded
                if model is None:
                    results_list.append({
                        'filename': None,
                        'predictions': None,
                        'original': filename,
                        'error': 'Model not loaded. Please check server logs.',
                        'report': None
                    })
                    continue
                
                try:
                    results = model(input_path, conf=0.1)
                except Exception as e:
                    results_list.append({
                        'filename': None,
                        'predictions': None,
                        'original': filename,
                        'error': f'Inference error: {str(e)}',
                        'report': None
                    })
                    continue
                
                # Filter bounding boxes to keep only highest confidence per class BEFORE saving image
                filtered_boxes = filter_boxes_by_highest_confidence(results[0].boxes)
                
                # Create filtered results for image saving
                filtered_results = results[0]
                filtered_results.boxes = filtered_boxes
                
                annotated_filename = f"annotated_{unique_id}_{filename}"
                annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
                filtered_results.save(filename=annotated_path)  # Save with filtered boxes
                predictions = []
                try:
                    from PIL import Image
                    with Image.open(input_path) as im:
                        img_shape = im.size[::-1]
                except Exception:
                    img_shape = (1, 1)
                for box in results[0].boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]
                    severity, description, part = get_severity_and_description(cls, conf, xyxy, img_shape)
                    predictions.append({
                        'class': cls,
                        'part': part,
                        'confidence': conf,
                        'bbox': xyxy,
                        'severity': severity,
                        'description': description
                    })
                
                # Filter predictions to keep only highest confidence per class
                filtered_predictions = filter_predictions_by_highest_confidence(predictions)
                
                # Log filtering results
                print(f"📊 Filtered {len(predictions)} total detections to {len(filtered_predictions)} unique classes")
                for pred in filtered_predictions:
                    print(f"   • {pred['part']}: Confidence {pred['confidence']:.2f}")
                
                # Generate PDF report with filtered predictions
                report_filename = generate_pdf_report(input_path, annotated_path, filtered_predictions, filename)
                results_list.append({
                    'filename': annotated_filename,
                    'predictions': filtered_predictions,  # Use filtered predictions
                    'original': filename,
                    'report': report_filename
                })
            else:
                results_list.append({
                    'filename': None,
                    'predictions': None,
                    'original': file.filename,
                    'error': 'Invalid file type',
                    'report': None
                })
        session['results_list'] = results_list
        session['error'] = None
        return redirect(url_for('index'))
    results_list = session.pop('results_list', None)
    error = session.pop('error', None)
    return render_template('index.html', results_list=results_list, error=error)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename), code=301)

@app.route('/reports/<filename>')
def download_report(filename):
    return redirect(url_for('static', filename='reports/' + filename), code=301)

if __name__ == '__main__':
    app.run(debug=True) 