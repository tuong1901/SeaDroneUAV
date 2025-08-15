#!/usr/bin/env python3
"""
Quick test script to validate all 5 YOLO models can be loaded and work properly
without actually training them.
"""

import sys
import os
sys.path.insert(0, './ultralytics')

try:
    from ultralytics import YOLO
    import torch
    import yaml
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

def test_model_loading():
    """Test loading all 5 models"""
    models = {
        'Model1_C2fCBAMv2_P2P3P4': 'model1_c2fcbamv2_p2p3p4.yaml',
        'Model2_MobileNetV3_P3P4P5': 'model2_mobilenetv3_p3p4p5.yaml', 
        'Model3_MobileNetV3_P2P3P4': 'model3_mobilenetv3_p2p3p4.yaml',
        'Model4_MobileNetV3_P2P3P4_CBAM': 'model4_mobilenetv3_p2p3p4_cbam_head.yaml',
        'Model5_YOLOv8_C2fCBAMv2_P2P3P4': 'model5_yolov8_c2fcbamv2_p2p3p4.yaml'
    }
    
    print("Testing all 5 models...")
    print("=" * 50)
    
    results = {}
    
    for model_name, config_path in models.items():
        print(f"\nTesting {model_name}...")
        print(f"Config: {config_path}")
        
        if not os.path.exists(config_path):
            print(f"✗ Config file not found: {config_path}")
            results[model_name] = "Config file missing"
            continue
            
        try:
            # Test YAML loading
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            print(f"✓ YAML config loaded successfully")
            
            # Test model initialization  
            model = YOLO(config_path)
            print(f"✓ Model initialized successfully")
            
            # Test forward pass with dummy input
            dummy_input = torch.randn(1, 3, 640, 640)
            with torch.no_grad():
                outputs = model.model(dummy_input)
            
            if isinstance(outputs, (list, tuple)):
                output_shapes = [x.shape for x in outputs]
            else:
                output_shapes = outputs.shape
                
            print(f"✓ Forward pass successful")
            print(f"  Output shapes: {output_shapes}")
            
            results[model_name] = "SUCCESS"
            
        except Exception as e:
            print(f"✗ Error: {e}")
            results[model_name] = f"ERROR: {str(e)}"
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    success_count = 0
    for model_name, result in results.items():
        status = "✓" if result == "SUCCESS" else "✗"
        print(f"{status} {model_name}: {result}")
        if result == "SUCCESS":
            success_count += 1
    
    print(f"\nSuccessful models: {success_count}/{len(models)}")
    
    if success_count == len(models):
        print("🎉 All models are ready for training!")
    else:
        print("⚠️  Some models have issues that need to be fixed before training.")

if __name__ == "__main__":
    test_model_loading() 