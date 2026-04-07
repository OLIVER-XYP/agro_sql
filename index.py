import os
import json
from safetensors import safe_open

# 1. 你的模型路径 (请确保修改正确)
model_path = "/volume/pt-coder/users/hxyan/sql-posttrain/cold_sft/ckpts/checkpoint-415/merged_model"
index_filename = "model.safetensors.index.json"

def create_index(directory):
    print(f"正在扫描目录: {directory} ...")
    weight_map = {}
    total_size = 0
    
    # 获取所有的 safetensors 文件
    files = [f for f in os.listdir(directory) if f.endswith(".safetensors")]
    files.sort()
    
    if not files:
        print("错误: 没找到 .safetensors 文件！")
        return

    print(f"找到 {len(files)} 个权重文件，开始读取键值映射（这可能需要几秒钟）...")

    # 遍历每个文件，读取里面的参数名字
    for file in files:
        file_path = os.path.join(directory, file)
        file_size = os.path.getsize(file_path)
        total_size += file_size
        
        try:
            with safe_open(file_path, framework="pt", device="cpu") as f:
                keys = f.keys()
                for k in keys:
                    weight_map[k] = file
        except Exception as e:
            print(f"读取文件 {file} 失败: {e}")
            return

    # 构建新的 index 内容
    index_data = {
        "metadata": {
            "total_size": total_size
        },
        "weight_map": weight_map
    }

    # 保存回原来的文件 (建议先备份一下原来的)
    output_path = os.path.join(directory, index_filename)
    
    # 备份
    if os.path.exists(output_path):
        os.rename(output_path, output_path + ".bak")
        print(f"已备份旧索引文件为: {index_filename}.bak")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)
    
    print(f"成功！新的索引文件已生成: {output_path}")
    print("现在可以重新尝试运行推理脚本了。")

if __name__ == "__main__":
    create_index(model_path)