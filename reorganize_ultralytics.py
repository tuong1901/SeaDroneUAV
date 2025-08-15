#!/usr/bin/env python3
"""
Script để gộp 2 thư mục ultralytics thành 1
Giữ lại thư mục chính và gỡ bỏ thư mục con lồng nhau
"""

import os
import shutil
import sys

def reorganize_ultralytics():
    """Reorganize ultralytics directory structure"""
    
    # Đường dẫn thư mục chính
    outer_ultralytics = "ultralytics"
    inner_ultralytics = os.path.join(outer_ultralytics, "ultralytics")
    
    # Kiểm tra cấu trúc hiện tại
    if not os.path.exists(outer_ultralytics):
        print("❌ Thư mục ultralytics không tồn tại")
        return False
        
    if not os.path.exists(inner_ultralytics):
        print("❌ Thư mục ultralytics/ultralytics không tồn tại")
        return False
    
    print("🔍 Tìm thấy cấu trúc thư mục lồng nhau:")
    print(f"   - {outer_ultralytics}/")
    print(f"   - {inner_ultralytics}/")
    
    # Tạo thư mục backup
    backup_dir = "ultralytics_backup"
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    
    print("📦 Tạo backup...")
    shutil.copytree(outer_ultralytics, backup_dir)
    
    # Tạo thư mục tạm
    temp_dir = "ultralytics_temp"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    print("🔄 Đang reorganize...")
    
    try:
        # Copy nội dung inner vào temp
        shutil.copytree(inner_ultralytics, temp_dir)
        
        # Xóa thư mục ultralytics cũ
        shutil.rmtree(outer_ultralytics)
        
        # Rename temp thành ultralytics
        shutil.move(temp_dir, outer_ultralytics)
        
        print("✅ Hoàn thành! Cấu trúc mới:")
        print(f"   - {outer_ultralytics}/ (chỉ 1 thư mục)")
        print(f"   - {backup_dir}/ (backup)")
        
        return True
        
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        
        # Khôi phục từ backup
        if os.path.exists(backup_dir):
            if os.path.exists(outer_ultralytics):
                shutil.rmtree(outer_ultralytics)
            shutil.copytree(backup_dir, outer_ultralytics)
            print("🔄 Đã khôi phục từ backup")
        
        return False

def show_current_structure():
    """Hiển thị cấu trúc thư mục hiện tại"""
    print("\n📁 Cấu trúc thư mục hiện tại:")
    
    if os.path.exists("ultralytics"):
        print("ultralytics/")
        
        # Hiển thị các thư mục con
        for item in os.listdir("ultralytics"):
            item_path = os.path.join("ultralytics", item)
            if os.path.isdir(item_path):
                print(f"  ├── {item}/")
                
                # Kiểm tra nếu có thư mục ultralytics bên trong
                if item == "ultralytics":
                    print("  │   ├── (thư mục ultralytics lồng nhau)")
                    for subitem in os.listdir(item_path)[:5]:  # Chỉ hiển thị 5 item đầu
                        print(f"  │   ├── {subitem}")
                    if len(os.listdir(item_path)) > 5:
                        print(f"  │   └── ... và {len(os.listdir(item_path)) - 5} items khác")
            else:
                print(f"  ├── {item}")
    else:
        print("❌ Thư mục ultralytics không tồn tại")

if __name__ == "__main__":
    print("🚀 Script Reorganize Ultralytics")
    print("=" * 50)
    
    show_current_structure()
    
    # Hỏi người dùng có muốn tiếp tục không
    response = input("\n❓ Bạn có muốn gộp 2 thư mục ultralytics thành 1? (y/N): ").lower().strip()
    
    if response in ['y', 'yes']:
        print("\n🔄 Bắt đầu reorganize...")
        success = reorganize_ultralytics()
        
        if success:
            print("\n🎉 Thành công!")
            show_current_structure()
        else:
            print("\n💥 Thất bại!")
    else:
        print("\n⏹️  Đã hủy") 