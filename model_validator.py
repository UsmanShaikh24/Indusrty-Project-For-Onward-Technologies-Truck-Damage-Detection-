import os
import sys
import psutil
import torch
from ultralytics import YOLO
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelValidator:
    def __init__(self, model_path='best.pt'):
        self.model_path = Path(model_path)
        self.model = None
        self.validation_results = {}
        
    def check_file_exists(self):
        """Check if the model file exists and is accessible"""
        try:
            if not self.model_path.exists():
                return False, f"Model file not found: {self.model_path}"
            
            if not self.model_path.is_file():
                return False, f"Path is not a file: {self.model_path}"
                
            # Check file size
            file_size_mb = self.model_path.stat().st_size / (1024 * 1024)
            self.validation_results['file_size_mb'] = file_size_mb
            
            if file_size_mb > 500:  # Warning for files > 500MB
                logger.warning(f"Large model file detected: {file_size_mb:.1f}MB")
                
            return True, f"Model file found: {file_size_mb:.1f}MB"
            
        except Exception as e:
            return False, f"Error checking file: {str(e)}"
    
    def check_memory_requirements(self):
        """Check if system has enough memory to load the model"""
        try:
            # Get system memory info
            memory = psutil.virtual_memory()
            available_gb = memory.available / (1024**3)
            total_gb = memory.total / (1024**3)
            
            self.validation_results['available_memory_gb'] = available_gb
            self.validation_results['total_memory_gb'] = total_gb
            
            # Estimate model memory requirements (rough estimate: model size * 3-5x for inference)
            estimated_requirements_gb = (self.validation_results.get('file_size_mb', 250) / 1024) * 4
            
            if available_gb < estimated_requirements_gb:
                return False, f"Insufficient memory. Available: {available_gb:.1f}GB, Estimated required: {estimated_requirements_gb:.1f}GB"
            
            return True, f"Memory sufficient. Available: {available_gb:.1f}GB, Estimated required: {estimated_requirements_gb:.1f}GB"
            
        except Exception as e:
            return False, f"Error checking memory: {str(e)}"
    
    def validate_model_file(self):
        """Validate that the model file is a valid YOLO model"""
        try:
            logger.info("Loading model for validation...")
            self.model = YOLO(self.model_path)
            
            # Check model info
            model_info = self.model.info()
            self.validation_results['model_info'] = model_info
            
            # Check if model has required attributes
            if not hasattr(self.model, 'names'):
                return False, "Model missing 'names' attribute"
            
            if not hasattr(self.model, 'task'):
                return False, "Model missing 'task' attribute"
            
            # Verify it's a detection model
            if self.model.task != 'detect':
                return False, f"Model task is '{self.model.task}', expected 'detect'"
            
            # Check class names
            class_names = self.model.names
            if not class_names:
                return False, "Model has no class names defined"
            
            self.validation_results['class_names'] = class_names
            self.validation_results['num_classes'] = len(class_names)
            
            return True, f"Valid YOLO detection model with {len(class_names)} classes: {list(class_names.values())}"
            
        except Exception as e:
            return False, f"Error validating model: {str(e)}"
    
    def test_inference(self, test_image_path=None):
        """Test model inference on a sample image or dummy data"""
        try:
            if not self.model:
                return False, "Model not loaded"
            
            # Create a dummy image for testing if no test image provided
            if test_image_path and os.path.exists(test_image_path):
                logger.info(f"Testing inference on: {test_image_path}")
                results = self.model(test_image_path, verbose=False)
            else:
                logger.info("Testing inference with dummy data...")
                # Create a dummy tensor (1, 3, 640, 640) for testing
                dummy_input = torch.randn(1, 3, 640, 640)
                results = self.model(dummy_input, verbose=False)
            
            # Check if results are valid
            if not results or len(results) == 0:
                return False, "Model inference failed - no results returned"
            
            # Check result structure
            result = results[0]
            if not hasattr(result, 'boxes'):
                return False, "Model output missing 'boxes' attribute"
            
            return True, "Model inference test successful"
            
        except Exception as e:
            return False, f"Error during inference test: {str(e)}"
    
    def get_system_info(self):
        """Get system information for debugging"""
        try:
            system_info = {
                'python_version': sys.version,
                'torch_version': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
                'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
                'platform': sys.platform
            }
            
            if torch.cuda.is_available():
                system_info['cuda_version'] = torch.version.cuda
                system_info['gpu_name'] = torch.cuda.get_device_name(0)
                system_info['gpu_memory'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            
            self.validation_results['system_info'] = system_info
            return system_info
            
        except Exception as e:
            return {'error': str(e)}
    
    def run_full_validation(self, test_image_path=None):
        """Run complete validation suite"""
        logger.info("Starting model validation...")
        
        validation_steps = [
            ("File Check", self.check_file_exists),
            ("Memory Check", self.check_memory_requirements),
            ("System Info", lambda: (True, self.get_system_info())),
            ("Model Validation", self.validate_model_file),
            ("Inference Test", lambda: self.test_inference(test_image_path))
        ]
        
        all_passed = True
        validation_summary = {}
        
        for step_name, validation_func in validation_steps:
            logger.info(f"Running {step_name}...")
            try:
                passed, result = validation_func()
                validation_summary[step_name] = {
                    'passed': passed,
                    'result': result
                }
                if not passed:
                    all_passed = False
                    logger.error(f"{step_name} FAILED: {result}")
                else:
                    logger.info(f"{step_name} PASSED: {result}")
            except Exception as e:
                validation_summary[step_name] = {
                    'passed': False,
                    'result': f"Exception: {str(e)}"
                }
                all_passed = False
                logger.error(f"{step_name} EXCEPTION: {str(e)}")
        
        self.validation_results['validation_summary'] = validation_summary
        self.validation_results['overall_passed'] = all_passed
        
        return all_passed, validation_summary
    
    def get_validation_report(self):
        """Get a formatted validation report"""
        if not self.validation_results:
            return "No validation results available. Run run_full_validation() first."
        
        report = []
        report.append("=" * 60)
        report.append("MODEL VALIDATION REPORT")
        report.append("=" * 60)
        
        # File info
        if 'file_size_mb' in self.validation_results:
            report.append(f"Model File: {self.validation_results['file_size_mb']:.1f}MB")
        
        # Memory info
        if 'available_memory_gb' in self.validation_results:
            report.append(f"Available Memory: {self.validation_results['available_memory_gb']:.1f}GB")
        
        # Class info
        if 'class_names' in self.validation_results:
            report.append(f"Classes: {list(self.validation_results['class_names'].values())}")
        
        # System info
        if 'system_info' in self.validation_results:
            sys_info = self.validation_results['system_info']
            report.append(f"Platform: {sys_info.get('platform', 'Unknown')}")
            report.append(f"Python: {sys_info.get('python_version', 'Unknown')}")
            report.append(f"PyTorch: {sys_info.get('torch_version', 'Unknown')}")
            report.append(f"CUDA: {'Available' if sys_info.get('cuda_available') else 'Not Available'}")
        
        # Validation summary
        if 'validation_summary' in self.validation_results:
            report.append("\nValidation Results:")
            for step, result in self.validation_results['validation_summary'].items():
                status = "✓ PASS" if result['passed'] else "✗ FAIL"
                report.append(f"  {step}: {status}")
                if not result['passed']:
                    report.append(f"    Error: {result['result']}")
        
        # Overall result
        overall_status = "✓ ALL TESTS PASSED" if self.validation_results.get('overall_passed') else "✗ SOME TESTS FAILED"
        report.append(f"\nOverall Result: {overall_status}")
        report.append("=" * 60)
        
        return "\n".join(report)

def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate YOLO model file')
    parser.add_argument('--model', default='best.pt', help='Path to model file')
    parser.add_argument('--test-image', help='Path to test image for inference test')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    validator = ModelValidator(args.model)
    passed, summary = validator.run_full_validation(args.test_image)
    
    print(validator.get_validation_report())
    
    if not passed:
        sys.exit(1)
    else:
        print("\n✅ Model validation successful!")

if __name__ == "__main__":
    main()

