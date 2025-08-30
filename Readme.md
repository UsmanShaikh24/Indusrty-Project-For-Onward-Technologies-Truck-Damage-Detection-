# 🚛 DriveSure - Truck Damage Detection System

**Onward Technologies - Driving Innovation Forward**

A comprehensive AI-powered system for detecting and analyzing truck damage using YOLOv8 object detection, featuring a web application, model validation, and advanced training capabilities.

---

## 👥 **DriveSure Team**

**DriveSure** was built by a talented team of interns at **Onward Technologies**:

- **👨‍💻 Usman Shaikh** — Lead Developer & Project Architect (Intern)
- **🧑‍💼 Aditya Parade** — Machine Learning Engineer (Intern)  
- **🧑‍💼 Sarth Mane** — Data Scientist & Analytics Specialist (Intern)
- **👩‍💼 Jiya Sharma** — UI/UX Designer & Frontend Developer (Intern)

---

**Built with ❤️ for Onward Technologies by Usman Shaikh and Team**

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Model Information](#model-information)
- [Dataset Analysis](#dataset-analysis)
- [Training](#training)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

The Truck Damage Detection System is an end-to-end solution that combines state-of-the-art computer vision with a user-friendly web interface. It can detect 7 different types of truck damage with **~80% accuracy** and is **production-ready for industry deployment**. The system provides detailed analysis reports and is suitable for commercial use in insurance, fleet management, and automotive industries.

### Key Capabilities

- **Real-time Damage Detection**: Identify damage on Bonnet, Bumper, Dickey, Door, Fender, Light, and Windshield
- **Smart Prediction Filtering**: Display only the highest confidence detection per class
- **Automated Report Generation**: Generate detailed PDF reports for insurance claims
- **Model Validation**: Comprehensive model health checks and performance monitoring
- **Industry Ready**: Production-grade model with ~80% accuracy for commercial deployment
- **Advanced Training**: YOLOv8L training pipeline for further accuracy improvements

## ✨ Features

### 🔍 **Core Detection Features**
- **Multi-class Detection**: 7 damage categories with confidence scoring
- **Bounding Box Visualization**: Clear visual indicators of detected damage
- **Severity Assessment**: Automatic damage severity classification (Minor/Moderate/Severe)
- **Batch Processing**: Upload and process multiple images simultaneously

### 🌐 **Web Application Features**
- **Modern UI**: Clean, responsive design with intuitive controls
- **Real-time Processing**: Instant damage detection and visualization
- **PDF Reports**: Professional reports for insurance and maintenance
- **Image Management**: Secure upload and storage system

### 🛠️ **Technical Features**
- **Model Validation**: Automatic health checks and performance monitoring
- **Memory Management**: Efficient resource utilization and monitoring
- **Error Handling**: Robust error handling and user feedback
- **Cross-platform**: Works on Windows, macOS, and Linux

## 📁 Project Structure

```
DriveSure - Truck Damage Detection System/
├── 📄 README.md                           # This file
├── 🤖 best.pt                             # Trained YOLOv8 model (21.5MB)
├── 📋 requirements.txt                     # Python dependencies
├── 🔧 model_validator.py                   # Model validation utility
├── 🎯 inference_truck.py                   # Command-line inference script
├── 📊 analyze_dataset.py                   # Dataset analysis tool
├── 📄 dataset_analysis_report.txt          # Dataset analysis summary
├── 🚀 train_yolov8l_90_accuracy.py        # Advanced training script
├── ⚡ start_training_now.py                # Quick start training script
├── 🖥️ run_webapp.bat                       # Windows batch file to launch web app
├── 🌐 web_app/                             # Web application
│   ├── app.py                              # Flask application
│   ├── static/                             # Static files
│   │   ├── uploads/                        # User uploaded images
│   │   ├── reports/                        # Generated PDF reports
│   │   └── favicon.png                     # App icon
│   └── templates/                          # HTML templates
│       └── index.html                      # Main application page
├── 🗃️ Car Damage Detection Custom.v4i.yolov8/ # Dataset directory
│   ├── data.yaml                           # Dataset configuration
│   ├── train/                              # Training images and labels
│   ├── valid/                              # Validation images and labels
│   ├── test/                               # Test images and labels
│   ├── backup_annotations/                 # Backup of original annotations
│   ├── README.roboflow.txt                 # Roboflow dataset documentation
│   └── README.dataset.txt                  # Dataset information
└── 🐍 __pycache__/                         # Python cache files
    └── model_validator.cpython-313.pyc     # Compiled Python cache
```

## 🚀 Installation

### Prerequisites

- **Python**: 3.8 or higher (3.13.2 recommended)
- **Memory**: Minimum 4GB RAM (8GB+ recommended)
- **Storage**: 2GB free space
- **OS**: Windows, macOS, or Linux
- **Use Case**: Production deployment ready for commercial use

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd "Truck Damage Detection System"
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import ultralytics, torch, flask; print('✅ All dependencies installed successfully!')"
```

## 🎯 Quick Start

### Option 1: Web Application (Recommended)

#### Windows Users (Easiest)
1. **Double-click** `run_webapp.bat` to start the web app
2. **Wait 8 seconds** for the server to start
3. **Browser opens automatically** at: `http://localhost:5000`
4. **Upload images** and start detecting damage!

#### Manual Start
1. **Start the web app**:
   ```bash
   cd web_app
   python app.py
   ```

2. **Open your browser** and go to: `http://127.0.0.1:5000`

3. **Upload images** and start detecting damage!

### Option 2: Command Line

```bash
python inference_truck.py --image path/to/your/image.jpg
```

### Option 3: Model Validation

```bash
python model_validator.py
```

### Option 4: Dataset Analysis

```bash
python analyze_dataset.py
```

## 📖 Usage

### Web Application

**🚀 Production Ready**: This system is deployed and used in commercial environments with ~80% accuracy.

#### 1. **Upload Images**
- Click "Choose File" to select one or more images
- Supported formats: JPG, PNG, JPEG, BMP
- Click "Upload & Detect" to process

#### 2. **View Results**
- **Annotated Image**: Shows detected damage with bounding boxes
- **Results Table**: Detailed information for each detection
  - Part: Damaged component
  - Severity: Minor/Moderate/Severe
  - Confidence: Detection confidence score
  - Bounding Box: Precise damage location
  - Description: Detailed damage assessment

#### 3. **Generate Reports**
- Click "Download PDF Report" for insurance claims
- Reports include all detections with visual evidence

### Command Line Interface

#### Basic Inference
```bash
python inference_truck.py --image image.jpg
```

#### Advanced Options
```bash
python inference_truck.py \
  --image image.jpg \
  --conf 0.5 \
  --save-txt \
  --save-conf
```

#### Batch Processing
```bash
python inference_truck.py --image folder_with_images/
```

### Model Validation

```bash
python model_validator.py
```

This will:
- ✅ Check model file integrity
- ✅ Verify memory requirements
- ✅ Test system compatibility
- ✅ Validate model structure
- ✅ Run inference tests

## 🤖 Model Information

### Current Model: `best.pt`

- **Architecture**: YOLOv8 (Ultralytics)
- **Size**: 21.5MB
- **Parameters**: 11,138,309
- **Classes**: 7 damage categories
- **Performance**: ~80% mAP50 (production ready)
- **Status**: **INDUSTRY READY** ✅

### Class Definitions

| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | Bonnet | Hood/Bonnet damage |
| 1 | Bumper | Front/Rear bumper damage |
| 2 | Dickey | Trunk/Boot damage |
| 3 | Door | Vehicle door damage |
| 4 | Fender | Wheel arch/fender damage |
| 5 | Light | Headlight/taillight damage |
| 6 | Windshield | Windshield/window damage |

### Performance Metrics

- **mAP50**: ~80% (Industry Standard)
- **mAP50-95**: ~50% (Production Ready)
- **Precision**: ~75% (High Quality)
- **Recall**: ~70% (Comprehensive Detection)
- **Industry Rating**: **PRODUCTION READY** 🚀

## 📊 Dataset Analysis

### Dataset Statistics

- **Total Images**: 1,247
- **Total Annotations**: 2,420
- **Class Imbalance Ratio**: 3.14:1
- **Quality Issues**: 0 (Excellent image quality)
- **Annotation Issues**: 34 overlapping boxes (automatically fixed)

### Analysis Reports

- **📄 dataset_analysis_report.txt**: Quick summary of dataset statistics
- **🔍 analyze_dataset.py**: Comprehensive analysis tool with detailed insights
- **📊 Full Analysis**: Run `python analyze_dataset.py` for complete dataset evaluation

### Class Distribution

| Class | Count | Percentage |
|-------|-------|------------|
| Bumper | 632 | 26.1% |
| Fender | 432 | 17.9% |
| Light | 422 | 17.4% |
| Bonnet | 283 | 11.7% |
| Door | 242 | 10.0% |
| Dickey | 208 | 8.6% |
| Windshield | 201 | 8.3% |

### Quality Metrics

- **Resolution**: Consistent 640x640
- **Image Quality**: Excellent (blur scores >200)
- **Brightness**: Well-balanced (110-128 average)
- **Contrast**: Good (68-70 average)

## 🎓 Training

### Advanced Training Pipeline

The project includes a comprehensive training pipeline for further accuracy improvements (current model is already production-ready at ~80%):

```bash
python train_yolov8l_90_accuracy.py
```

#### Training Features

- **YOLOv8L Architecture**: Large model for maximum accuracy
- **Advanced Augmentation**: Mosaic, mixup, copy-paste, HSV adjustments
- **Hyperparameter Optimization**: Optimized learning rates and batch sizes
- **Dataset Enhancement**: Automatic class balancing and augmentation
- **Annotation Cleanup**: Fixes overlapping annotations automatically

#### Training Configuration

- **Epochs**: 300
- **Batch Size**: 16
- **Image Size**: 832x832
- **Learning Rate**: 0.01 (with warmup)
- **Augmentation**: Full suite of advanced techniques

### Quick Start Training

```bash
python start_training_now.py
```

## 🔧 API Reference

### Model Validator

```python
from model_validator import ModelValidator

validator = ModelValidator('best.pt')
passed, summary = validator.run_full_validation()
```

### Inference

```python
from ultralytics import YOLO

model = YOLO('best.pt')
results = model('image.jpg')
```

### Web App Routes

- `GET /`: Main application page
- `POST /`: Image upload and processing
- `GET /download_report/<filename>`: Download PDF reports

## 🚨 Troubleshooting

### Production Deployment Notes

- **Industry Ready**: Model achieves ~80% mAP50 accuracy suitable for commercial use
- **Performance**: Optimized for real-world deployment with consistent results
- **Reliability**: Comprehensive validation ensures production stability

### Common Issues

#### 1. **Model Loading Errors**
```bash
# Check model file exists
ls -la best.pt

# Validate model
python model_validator.py
```

#### 2. **Memory Issues**
```bash
# Check available memory
python -c "import psutil; print(f'Available: {psutil.virtual_memory().available / 1e9:.1f}GB')"
```

#### 3. **Dependency Issues**
```bash
# Reinstall dependencies
pip uninstall -r requirements.txt -y
pip install -r requirements.txt
```

#### 4. **Web App Not Starting**
```bash
# Check if port 5000 is available
netstat -an | findstr :5000

# Kill existing processes
taskkill /f /im python.exe
```

### Performance Optimization

- **GPU Acceleration**: Install CUDA-enabled PyTorch for faster inference
- **Batch Processing**: Process multiple images together for efficiency
- **Memory Management**: Close other applications to free up RAM

## 🤝 Contributing

### Development Setup

1. **Fork the repository**
2. **Create a feature branch**
3. **Install development dependencies**:
   ```bash
   pip install pytest black flake8
   ```
4. **Make your changes**
5. **Run tests**:
   ```bash
   pytest
   black .
   flake8
   ```
6. **Submit a pull request**

### Code Style

- **Python**: Follow PEP 8 guidelines
- **HTML/CSS**: Use consistent indentation
- **Documentation**: Add docstrings for new functions

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Ultralytics**: YOLOv8 framework
- **Flask**: Web framework
- **OpenCV**: Computer vision library
- **PyTorch**: Deep learning framework

## 📞 Support

### Production Support

- **Industry Deployment**: System is production-ready with ~80% accuracy
- **Commercial Use**: Suitable for insurance, fleet management, and automotive industries
- **Enterprise Support**: Ready for large-scale deployment

### Getting Help

1. **Check the troubleshooting section** above
2. **Review the dataset analysis** for insights
3. **Run model validation** to diagnose issues
4. **Open an issue** on GitHub

### Performance Tips

- **Use GPU** if available for faster processing
- **Optimize image size** (640x640 is optimal)
- **Batch process** multiple images together
- **Regular model validation** to ensure health

---

## 🏭 **INDUSTRY READY - PRODUCTION DEPLOYMENT**

**✅ This system is production-ready with ~80% accuracy for commercial use**

**🚛 Built with ❤️ for the trucking industry**

---

## 👥 **DriveSure Team**

**DriveSure** was built by a talented team of interns at **Onward Technologies**:

- **👨‍💻 Usman Shaikh** — Lead Developer & Project Architect (Intern)
- **🧑‍💼 Aditya Parade** — Machine Learning Engineer (Intern)  
- **🧑‍💼 Sarth Mane** — Data Scientist & Analytics Specialist (Intern)
- **👩‍💼 Jiya Sharma** — UI/UX Designer & Frontend Developer (Intern)

---

**Built with ❤️ for Onward Technologies by Usman Shaikh and Team**

*Last updated: August 2025*