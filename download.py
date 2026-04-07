import os
from huggingface_hub import snapshot_download

# # 设置国内镜像源（可选）
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "Qwen/Qwen2.5-Coder-32B-Instruct"
local_dir = "/volume/pt-coder/users/hxyan/agentic-sql/model/Qwen2.5-Coder-32B-Instruct"
    
# 开始下载
snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
    # 如果你只想下载特定文件（例如只想要权重和配置，不需要safetensors以外的格式）
    # allow_patterns=["*.json", "*.safetensors", "*.py", "*.md", "*.txt"]
)

print(f"Model downloaded to: {local_dir}")