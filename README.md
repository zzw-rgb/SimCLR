# SimCLR 图像分类项目

本项目使用 SimCLR 做两阶段训练：

1. 第一阶段 `trainstage1.py`：无监督对比学习，训练特征提取器。
2. 第二阶段 `trainstage2.py`：加载第一阶段权重，只训练分类层。
3. 测试与推理：`test.py` 用测试集评估，`main.py` 对单张图片或一个文件夹中的图片分类。

## 文件结构

请严格保持下面的目录结构，尤其是 `dataset/train` 和 `dataset/test` 下面的类别文件夹名称要一致。

```text
SimCLR/
├── config.py                 # 全局配置：数据路径、权重路径、数据增强等
├── trainstage1.py            # 第一阶段：SimCLR 无监督对比学习训练
├── trainstage2.py            # 第二阶段：监督分类训练
├── test.py                   # 测试集评估
├── main.py                   # 单张图片/文件夹批量推理
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明
├── dataset/
│   ├── train/
│   │   ├── butterfly/
│   │   ├── cow/
│   │   ├── elephant/
│   │   ├── sheep/
│   │   └── squirrel/
│   └── test/
│       ├── butterfly/
│       ├── cow/
│       ├── elephant/
│       ├── sheep/
│       └── squirrel/
├── model/
│   ├── __init__.py
│   └── SimCLR.py             # SimCLR 网络结构和对比学习损失
├── utils/
│   ├── __init__.py
│   ├── loaddataset.py        # 第一阶段使用的数据集封装
│   ├── run_utils.py          # runs 输出、best 权重、曲线图保存工具
│   └── showbyvisdom.py       # 训练曲线可视化
├── weights/                  # 保存当前训练的 best/latest 权重
└── runs/                     # 保存当前训练的结构、日志、曲线图和可选 checkpoint
```

## 环境安装

建议先创建虚拟环境，再安装依赖：

```powershell
pip install -r requirements.txt
```

如果需要使用 GPU，请确保安装的是 CUDA 版 `torch` 和 `torchvision`；否则程序会自动使用 CPU。

## 数据集要求

当前代码按 `ImageFolder` 格式读取数据：

- `dataset/train/类别名/图片文件`
- `dataset/test/类别名/图片文件`
- `train` 和 `test` 下的类别文件夹名称必须一致
- 支持常见图片格式，例如 `.jpg`、`.png`、`.jpeg`

类别顺序会自动从 `dataset/train` 的文件夹名读取，不需要在代码里手动写死。

## 训练流程

第一阶段训练：

```powershell
python trainstage1.py --batch_size 64 --max_epoch 5
```

训练后会保存：

```text
weights/model_stage1_best.pth
weights/model_stage1_latest.pth
runs/stage1/model_structure.txt
runs/stage1/stage1_loss.png
runs/stage1/checkpoints/model_stage1_best.pth
```

第二阶段训练：

```powershell
python trainstage2.py --batch_size 64 --max_epoch 5
```

默认会加载 `weights/model_stage1_best.pth`，训练后保存：

```text
weights/model_stage2_best.pth
weights/model_stage2_latest.pth
runs/stage2/model_structure.txt
runs/stage2/stage2_loss.png
runs/stage2/checkpoints/model_stage2_best.pth
```

每次重新运行 `trainstage1.py` 会覆盖 `runs/stage1`，重新运行 `trainstage2.py` 会覆盖 `runs/stage2`。`weights` 目录中的 best/latest 也会被当前这次训练结果覆盖。

如果想从 `runs` 里选择模型，可以直接把 checkpoint 文件或 stage 目录传给 `--pre_model`：

```powershell
python trainstage2.py --pre_model runs/stage1
python test.py --pre_model runs/stage2
python test.py --pre_model runs/stage2/checkpoints/model_stage2_epoch5.pth
```

## 测试

```powershell
python test.py --batch_size 128
```

默认加载：

```text
weights/model_stage2_best.pth
```

## 图片推理

```powershell
python main.py --input_path your_image.jpg --mode image
```

`main.py` 支持三种推理模式：

- `--mode image`：识别单张图片。
- `--mode folder`：识别一个文件夹下的图片。
- `--mode auto`：自动判断 `--input_path` 是图片还是文件夹，默认值。

也可以直接使用自动模式：

```powershell
python main.py --input_path your_image.jpg
```

批量识别文件夹中的图片：

```powershell
python main.py --input_path image_pth --mode folder
```

如果文件夹中还有子文件夹，可以加 `--recursive` 递归查找图片：

```powershell
python main.py --input_path image_pth --mode folder --recursive
```

如果只想在终端打印预测结果，不弹窗显示图片，可以加 `--no_show`：

```powershell
python main.py --input_path image_pth --mode folder --no_show
```

如果想把标注后的结果图片保存到指定目录，可以使用 `--save_dir`：

```powershell
python main.py --input_path image_pth --mode folder --save_dir result --no_show
```

如果权重文件不在默认位置，可以手动指定：

```powershell
python main.py --input_path your_image.jpg --pre_model weights/model_stage2_best.pth
```

旧参数 `--img_path` 仍然可以使用，效果和 `--input_path` 一样：

```powershell
python main.py --img_path your_image.jpg
```

## 常用参数

- `--batch_size`：每批图片数量，显存或内存不足时调小。
- `--max_epoch`：训练轮数。
- `--num_workers`：数据加载进程数。Windows 下默认是 `0`，确认稳定后可以适当调大。
- `--pre_model`：指定加载的模型权重路径。
- `--save_interval`：训练时每隔多少个 epoch 在 `runs/stage*/checkpoints` 额外保存一个编号 checkpoint，设为 `0` 可以关闭。
- `--eval_interval`：第二阶段每隔多少个 epoch 评估一次并挑选 best，默认每个 epoch 都评估。
- `--input_path`：推理时指定待识别的图片或文件夹路径。
- `--img_path`：兼容旧版本的推理路径参数，推荐新代码使用 `--input_path`。
- `--mode`：推理模式，可选 `auto`、`image`、`folder`。
- `--recursive`：文件夹推理时递归查找子文件夹中的图片。
- `--save_dir`：保存推理后带文字标注的结果图片。
- `--no_show`：推理时不弹出 OpenCV 图片窗口，只打印预测结果。

## 注意事项

- 第一次跑第二阶段前，必须先跑第一阶段，否则找不到 `model_stage1_best.pth`。
- 第一次跑测试或图片推理前，必须先跑第二阶段，否则找不到 `model_stage2_best.pth`。
- 如果修改了类别文件夹，建议删除旧权重后重新训练，避免分类层维度不一致。
- 训练日志和图片会写到 `runs/stage1`、`runs/stage2`，其中包括 `stage1_loss.png`、`stage2_loss.png`。
