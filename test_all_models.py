#!/usr/bin/env python3
"""
Script để test tất cả 5 models sau khi fix
"""

from ultralytics import YOLO
import sys

def test_all_models():
    """Test loading tất cả 5 models"""
    
    models = [
        ('model1_c2fcbamv2_p2p3p4.yaml', 'Model1_C2fCBAMv2_P2P3P4'),
        ('model2_mobilenetv3_p3p4p5.yaml', 'Model2_MobileNetV3_P3P4P5'), 
        ('model3_mobilenetv3_p2p3p4.yaml', 'Model3_MobileNetV3_P2P3P4'),
        ('model4_mobilenetv3_p2p3p4_cbam_head.yaml', 'Model4_MobileNetV3_P2P3P4_CBAM'),
        ('model5_yolov8_c2fcbamv2_p2p3p4.yaml', 'Model5_YOLOv8_C2fCBAMv2_P2P3P4')
    ]
    
    print("🧪 Testing Model Loading Status")
    print("=" * 50)
    
    success_count = 0
    total_count = len(models)
    
    for config, name in models:
        try:
            model = YOLO(config)
            print(f'✅ {name} loaded successfully')
            success_count += 1
        except Exception as e:
            print(f'❌ {name} failed: {str(e)[:70]}...')
    
    print("=" * 50)
    print(f"📊 Results: {success_count}/{total_count} models loaded successfully")
    
    if success_count == total_count:
        print("🎉 ALL MODELS WORKING! Ready to train!")
        return True
    else:
        print("⚠️  Some models still have issues")
        return False

if __name__ == "__main__":
    test_all_models() 