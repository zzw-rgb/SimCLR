import argparse
import os
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

import config
from model import SimCLR
from utils import run_utils


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def show_dataset(index):
    """简单查看本地测试集中的图片和类别。"""
    eval_dataset = ImageFolder(root=config.test_data_path)
    print(len(eval_dataset))
    print(eval_dataset.class_to_idx, eval_dataset.classes)
    img, target = eval_dataset[index][0], eval_dataset[index][1]

    import matplotlib.pyplot as plt
    plt.figure(str(target))
    plt.imshow(img)
    plt.show()


def get_device():
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:" + str(config.gpu_name))
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    return DEVICE


def load_stage2_model(pre_model, num_class, device):
    pre_model = run_utils.resolve_model_path(pre_model, "stage2")
    if not os.path.exists(pre_model):
        raise FileNotFoundError(f"找不到第二阶段权重：{pre_model}，请先运行 trainstage2.py。")
    print("load stage2 model:", pre_model)

    model = SimCLR.SimCLRStage2(num_class=num_class).to(device)
    model.load_state_dict(torch.load(pre_model, map_location='cpu'), strict=False)
    model.eval()
    return model


def predict_image(model, device, image_path, index2class):
    ori_img = cv2.imread(str(image_path), 1)
    if ori_img is None:
        raise ValueError(f"OpenCV 读取图片失败：{image_path}")

    # OpenCV 读到的是 BGR；训练和测试使用 RGB，这里要转回 RGB 后再做 transform。
    rgb_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    img = config.main_transform(pil_img).unsqueeze(dim=0).to(device)

    with torch.no_grad():
        pred = model(img)
        prediction = torch.argsort(pred, dim=-1, descending=True)

    label = index2class[prediction[:, 0].item()]
    cv2.putText(ori_img, "this is " + label, (30, 30), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 1)
    return label, ori_img


def collect_image_paths(input_path, mode, recursive):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"找不到待预测路径：{input_path}")

    if mode == "auto":
        mode = "folder" if input_path.is_dir() else "image"

    if mode == "image":
        if not input_path.is_file():
            raise ValueError(f"--mode image 需要传入图片文件：{input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"--mode folder 需要传入文件夹：{input_path}")

    pattern = "**/*" if recursive else "*"
    image_paths = [
        path for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_paths.sort()
    if not image_paths:
        raise FileNotFoundError(f"文件夹中没有找到图片：{input_path}")
    return image_paths


def save_result(result_img, image_path, input_path, save_dir):
    save_dir = Path(save_dir)
    input_path = Path(input_path)

    if input_path.is_dir():
        relative_path = image_path.resolve().relative_to(input_path.resolve())
    else:
        relative_path = image_path.name

    save_path = save_dir / relative_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), result_img)
    return save_path


def main(args):
    input_path = args.input_path or args.img_path
    if input_path is None:
        raise ValueError("请使用 --input_path 或 --img_path 指定待预测图片/文件夹。")

    class_dataset = ImageFolder(root=config.train_data_path)
    index2class = class_dataset.classes
    print("class:", index2class)

    device = get_device()
    model = load_stage2_model(args.pre_model, len(index2class), device)
    image_paths = collect_image_paths(input_path, args.mode, args.recursive)

    for image_path in image_paths:
        label, result_img = predict_image(model, device, image_path, index2class)
        print(f"{image_path}: {label}")

        if args.save_dir:
            save_path = save_result(result_img, image_path, input_path, args.save_dir)
            print(f"saved: {save_path}")

        if not args.no_show:
            cv2.imshow("prediction", result_img)
            key = cv2.waitKey(0)
            if key in (27, ord("q"), ord("Q")):
                break

    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    # show_dataset(2)

    parser = argparse.ArgumentParser(description='main SimCLR')
    parser.add_argument('--pre_model', default=config.stage2_model, type=str, help='第二阶段保存的权重路径')
    parser.add_argument('--input_path', default=None, type=str, help='待预测图片或文件夹路径')
    parser.add_argument('--img_path', default='img_path', type=str, help='兼容旧参数：待预测图片或文件夹路径')
    parser.add_argument('--mode', default='auto', choices=['auto', 'image', 'folder'], help='识别模式：auto 自动判断，image 单张图片，folder 文件夹')
    parser.add_argument('--recursive', action='store_true', help='识别文件夹时递归查找子文件夹中的图片')
    parser.add_argument('--save_dir', default=None, type=str, help='可选：保存标注后的预测结果图片')
    parser.add_argument('--no_show', action='store_true', help='不弹窗显示图片，只在终端打印结果')

    args = parser.parse_args()
    main(args)
