#!/usr/bin/env python3
"""
Script to train and compare 5 different YOLO models:
1. Model 1: C2fCBAMv2 backbone with P2P3P4 outputs
2. Model 2: MobileNetV3 backbone with P3P4P5 outputs  
3. Model 3: MobileNetV3 backbone with P2P3P4 outputs
4. Model 4: MobileNetV3 backbone with P2P3P4 + CBAM head
5. Model 5: YOLOv8 C2fCBAMv2 backbone with P2P3P4 outputs
"""

import sys
import os
import time
import json
from pathlib import Path

# Add local ultralytics to path
sys.path.insert(0, './ultralytics')

try:
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    import torch
    import yaml
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure ultralytics is properly installed")
    sys.exit(1)

class ModelTrainer:
    def __init__(self):
        self.models_config = {
            'Model1_C2fCBAMv2_P2P3P4': {
                'config': 'model1_c2fcbamv2_p2p3p4.yaml',
                'description': 'C2fCBAMv2 backbone with P2P3P4 outputs'
            },
            'Model2_MobileNetV3_P3P4P5': {
                'config': 'model2_mobilenetv3_p3p4p5.yaml',
                'description': 'MobileNetV3 backbone with P3P4P5 outputs'
            },
            'Model3_MobileNetV3_P2P3P4': {
                'config': 'model3_mobilenetv3_p2p3p4.yaml',
                'description': 'MobileNetV3 backbone with P2P3P4 outputs'
            },
            'Model4_MobileNetV3_P2P3P4_CBAM': {
                'config': 'model4_mobilenetv3_p2p3p4_cbam_head.yaml',
                'description': 'MobileNetV3 backbone with P2P3P4 + CBAM head'
            },
            'Model5_YOLOv8_C2fCBAMv2_P2P3P4': {
                'config': 'model5_yolov8_c2fcbamv2_p2p3p4.yaml',
                'description': 'YOLOv8 C2fCBAMv2 backbone with P2P3P4 outputs'
            }
        }
        
        self.training_params = {
            'epochs': 100,
            'imgsz': 640,
            'batch': 16,
            'lr0': 0.01,
            'patience': 20,
            'save_period': 10,
            'workers': 8,
            'device': 'auto'
        }
        
        self.results = {}
        
    def check_dataset(self):
        """Check if dataset configuration exists"""
        if not os.path.exists('dataset.yaml'):
            print("Creating basic dataset.yaml configuration...")
            dataset_config = {
                'path': './data',
                'train': 'train/images',
                'val': 'val/images',
                'test': 'test/images',
                'nc': 80,
                'names': [f'class_{i}' for i in range(80)]
            }
            
            with open('dataset.yaml', 'w') as f:
                yaml.dump(dataset_config, f, default_flow_style=False)
            
            print("Dataset configuration created. Please update with your actual dataset paths.")
            return False
        return True
    
    def validate_model_config(self, config_path):
        """Validate model configuration file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            required_keys = ['backbone', 'head', 'nc']
            for key in required_keys:
                if key not in config:
                    print(f"Missing required key '{key}' in {config_path}")
                    return False
            
            print(f"✓ Model config {config_path} is valid")
            return True
            
        except Exception as e:
            print(f"Error validating {config_path}: {e}")
            return False
    
    def test_model_loading(self, config_path, model_name):
        """Test if model can be loaded without errors"""
        try:
            print(f"Testing model loading for {model_name}...")
            model = YOLO(config_path)
            
            # Test with dummy input
            dummy_input = torch.randn(1, 3, 640, 640)
            if torch.cuda.is_available():
                model.model.cuda()
                dummy_input = dummy_input.cuda()
            
            with torch.no_grad():
                output = model.model(dummy_input)
            
            print(f"✓ {model_name} loaded successfully")
            print(f"  - Output shapes: {[x.shape for x in output] if isinstance(output, (list, tuple)) else output.shape}")
            return True
            
        except Exception as e:
            print(f"✗ {model_name} failed to load: {e}")
            return False
    
    def train_model(self, model_name, config_path):
        """Train a single model"""
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"Config: {config_path}")
        print(f"{'='*60}")
        
        try:
            # Initialize model
            model = YOLO(config_path)
            
            # Start training
            start_time = time.time()
            
            results = model.train(
                data='dataset.yaml',
                epochs=self.training_params['epochs'],
                imgsz=self.training_params['imgsz'],
                batch=self.training_params['batch'],
                lr0=self.training_params['lr0'],
                patience=self.training_params['patience'],
                save_period=self.training_params['save_period'],
                workers=self.training_params['workers'],
                device=self.training_params['device'],
                project='runs/detect',
                name=model_name,
                exist_ok=True,
                verbose=True
            )
            
            training_time = time.time() - start_time
            
            # Store results
            self.results[model_name] = {
                'status': 'completed',
                'training_time': training_time,
                'best_epoch': results.best_epoch if hasattr(results, 'best_epoch') else 'N/A',
                'final_metrics': {
                    'mAP50': float(results.results_dict.get('metrics/mAP50(B)', 0)),
                    'mAP50-95': float(results.results_dict.get('metrics/mAP50-95(B)', 0)),
                    'precision': float(results.results_dict.get('metrics/precision(B)', 0)),
                    'recall': float(results.results_dict.get('metrics/recall(B)', 0)),
                } if hasattr(results, 'results_dict') else {},
                'model_path': f'runs/detect/{model_name}/weights/best.pt',
                'config_used': config_path
            }
            
            print(f"✓ {model_name} training completed successfully!")
            print(f"  Training time: {training_time:.2f} seconds")
            
            return True
            
        except Exception as e:
            print(f"✗ {model_name} training failed: {e}")
            self.results[model_name] = {
                'status': 'failed',
                'error': str(e),
                'config_used': config_path
            }
            return False
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        print(f"\n{'='*60}")
        print("EVALUATING TRAINED MODELS")
        print(f"{'='*60}")
        
        for model_name, result in self.results.items():
            if result['status'] == 'completed':
                try:
                    print(f"\nEvaluating {model_name}...")
                    model_path = result['model_path']
                    
                    if os.path.exists(model_path):
                        model = YOLO(model_path)
                        eval_results = model.val(data='dataset.yaml')
                        
                        # Update results with evaluation metrics
                        result['evaluation'] = {
                            'mAP50': float(eval_results.box.map50),
                            'mAP50-95': float(eval_results.box.map),
                            'precision': float(eval_results.box.mp),
                            'recall': float(eval_results.box.mr),
                        }
                        print(f"✓ {model_name} evaluation completed")
                    else:
                        print(f"✗ Model weights not found: {model_path}")
                        
                except Exception as e:
                    print(f"✗ {model_name} evaluation failed: {e}")
    
    def generate_comparison_report(self):
        """Generate detailed comparison report"""
        print(f"\n{'='*80}")
        print("MODEL COMPARISON REPORT")
        print(f"{'='*80}")
        
        # Summary table
        print(f"\n{'Model':<35} {'Status':<12} {'mAP50':<8} {'mAP50-95':<10} {'Training Time':<15}")
        print("-" * 80)
        
        successful_models = []
        failed_models = []
        
        for model_name, result in self.results.items():
            status = result['status']
            if status == 'completed':
                metrics = result.get('evaluation', result.get('final_metrics', {}))
                map50 = metrics.get('mAP50', 0)
                map50_95 = metrics.get('mAP50-95', 0)
                train_time = result.get('training_time', 0)
                
                print(f"{model_name:<35} {'✓ Success':<12} {map50:<8.3f} {map50_95:<10.3f} {train_time:<15.1f}s")
                successful_models.append((model_name, map50, map50_95))
            else:
                failed_models.append((model_name, result.get('error', 'Unknown error')))
                print(f"{model_name:<35} {'✗ Failed':<12} {'N/A':<8} {'N/A':<10} {'N/A':<15}")
        
        # Best performing models
        if successful_models:
            print(f"\n{'='*50}")
            print("BEST PERFORMING MODELS")
            print(f"{'='*50}")
            
            # Sort by mAP50-95
            successful_models.sort(key=lambda x: x[2], reverse=True)
            
            print("\nRanked by mAP50-95:")
            for i, (name, map50, map50_95) in enumerate(successful_models, 1):
                print(f"{i}. {name}")
                print(f"   mAP50: {map50:.3f}, mAP50-95: {map50_95:.3f}")
                print(f"   Description: {self.models_config[name]['description']}")
        
        # Failed models summary
        if failed_models:
            print(f"\n{'='*50}")
            print("FAILED MODELS")
            print(f"{'='*50}")
            for name, error in failed_models:
                print(f"✗ {name}")
                print(f"  Error: {error}")
                print(f"  Config: {self.models_config[name]['config']}")
        
        # Save detailed results
        results_file = 'model_comparison_results.json'
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nDetailed results saved to: {results_file}")
    
    def run_all(self):
        """Run complete training and comparison pipeline"""
        print("Starting 5-Model Training and Comparison Pipeline")
        print(f"{'='*60}")
        
        # Check dataset
        if not self.check_dataset():
            print("Please configure your dataset and run again.")
            return
        
        # Validate all model configs
        print("\nValidating model configurations...")
        valid_models = []
        for model_name, config in self.models_config.items():
            config_path = config['config']
            if os.path.exists(config_path):
                if self.validate_model_config(config_path):
                    if self.test_model_loading(config_path, model_name):
                        valid_models.append((model_name, config_path))
            else:
                print(f"✗ Config file not found: {config_path}")
        
        if not valid_models:
            print("No valid models found to train!")
            return
        
        print(f"\nFound {len(valid_models)} valid models to train")
        
        # Train all valid models
        for model_name, config_path in valid_models:
            self.train_model(model_name, config_path)
            
            # Add small delay between trainings
            time.sleep(2)
        
        # Evaluate models
        self.evaluate_models()
        
        # Generate comparison report
        self.generate_comparison_report()
        
        print(f"\n{'='*60}")
        print("TRAINING PIPELINE COMPLETED!")
        print(f"{'='*60}")

def main():
    """Main function"""
    print("5-Model YOLO Training and Comparison Script")
    print("=" * 50)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name()}")
    else:
        print("CUDA not available, using CPU")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Run training pipeline
    try:
        trainer.run_all()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 