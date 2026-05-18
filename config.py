import os
from torchvision import transforms

# 是否优先使用 GPU；如果本机没有 CUDA，会自动退回 CPU。
use_gpu = True

# 默认使用第 0 张显卡，避免单卡机器上 cuda:1 不存在。
gpu_name = 0

# 本项目的数据集是 ImageFolder 结构：dataset/train/类别名、dataset/test/类别名。
train_data_path = os.path.join("dataset", "train")
test_data_path = os.path.join("dataset", "test")

# 模型权重统一保存到 weights 目录；每次训练的结构、日志和可选 checkpoint 保存到 runs 目录。
save_path = "weights"
run_path = "runs"
stage1_best_model = os.path.join(save_path, "model_stage1_best.pth")
stage2_best_model = os.path.join(save_path, "model_stage2_best.pth")
stage1_latest_model = os.path.join(save_path, "model_stage1_latest.pth")
stage2_latest_model = os.path.join(save_path, "model_stage2_latest.pth")

# 默认给下一阶段、测试和推理加载 best 权重。
stage1_model = stage1_best_model
stage2_model = stage2_best_model

# 兼容旧代码里使用 config.pre_model 的地方，默认指向最终分类模型。
pre_model = stage2_model

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(32),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

# 单张图片推理使用和测试集一致的预处理。
main_transform = test_transform
