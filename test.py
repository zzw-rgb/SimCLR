import argparse
import os

import torch
from torchvision.datasets import ImageFolder

import config
from model import SimCLR
from utils import run_utils


def test(args):
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:" + str(config.gpu_name))
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current device:", DEVICE)

    test_dataset = ImageFolder(root=config.test_data_path, transform=config.test_transform)
    test_data = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = SimCLR.SimCLRStage2(num_class=len(test_dataset.classes)).to(DEVICE)
    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage2")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"找不到第二阶段权重：{args.pre_model}，请先运行 trainstage2.py。")
    print("load stage2 model:", args.pre_model)
    model.load_state_dict(torch.load(args.pre_model, map_location='cpu'), strict=False)

    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0.0
    topk = min(5, len(test_dataset.classes))

    model.eval()
    with torch.no_grad():
        print("batch", " " * 1, "top1 acc", " " * 1, "top5 acc")
        for batch, (data, target) in enumerate(test_data):
            data, target = data.to(DEVICE), target.to(DEVICE)
            pred = model(data)

            total_num += data.size(0)
            prediction = torch.argsort(pred, dim=-1, descending=True)
            top1_acc = torch.sum((prediction[:, 0:1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            top5_acc = torch.sum((prediction[:, 0:topk] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_correct_1 += top1_acc
            total_correct_5 += top5_acc

            print("  {:02}  ".format(batch + 1), " {:02.3f}%  ".format(top1_acc / data.size(0) * 100),
                  "{:02.3f}%  ".format(top5_acc / data.size(0) * 100))

        print("all test dataset:", "top1 acc: {:02.3f}%".format(total_correct_1 / total_num * 100),
              "top5 acc:{:02.3f}%".format(total_correct_5 / total_num * 100))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='test SimCLR')
    parser.add_argument('--batch_size', default=512, type=int, help='')
    parser.add_argument('--pre_model', default=config.stage2_model, type=str, help='第二阶段保存的权重路径')
    parser.add_argument('--num_workers', default=0, type=int, help='Windows 下建议先用 0，确认稳定后再调大')

    args = parser.parse_args()
    test(args)
