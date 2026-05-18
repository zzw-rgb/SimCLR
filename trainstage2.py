import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import config
from model import SimCLR
from utils import run_utils


def evaluate(model, eval_data, device, num_classes):
    model.eval()
    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0
    topk = min(5, num_classes)

    with torch.no_grad():
        print("batch", " " * 1, "top1 acc", " " * 1, "top5 acc")
        for batch, (data, target) in enumerate(eval_data):
            data, target = data.to(device), target.to(device)
            pred = model(data)

            total_num += data.size(0)
            prediction = torch.argsort(pred, dim=-1, descending=True)
            top1_acc = torch.sum((prediction[:, 0:1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            top5_acc = torch.sum((prediction[:, 0:topk] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_correct_1 += top1_acc
            total_correct_5 += top5_acc

            print("  {:02}  ".format(batch + 1), " {:02.3f}%  ".format(top1_acc / data.size(0) * 100),
                  "{:02.3f}%  ".format(top5_acc / data.size(0) * 100))

    top1 = total_correct_1 / total_num * 100
    top5 = total_correct_5 / total_num * 100
    print("all eval dataset:", "top1 acc: {:02.3f}%".format(top1), "top5 acc:{:02.3f}%".format(top5))
    return top1, top5


# 第二阶段：加载第一阶段 encoder，只训练最后的分类层。
def train(args):
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:" + str(config.gpu_name))
        # 输入尺寸固定为 32x32，开启 benchmark 可以让 cuDNN 选择更快的卷积算法。
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current device:", DEVICE)

    train_dataset = ImageFolder(root=config.train_data_path, transform=config.train_transform)
    train_data = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    eval_dataset = ImageFolder(root=config.test_data_path, transform=config.test_transform)
    eval_data = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    if len(train_data) == 0:
        raise ValueError("训练集为空，请检查 dataset/train。")
    if len(eval_data) == 0:
        raise ValueError("测试集为空，请检查 dataset/test。")

    model = SimCLR.SimCLRStage2(num_class=len(train_dataset.classes)).to(DEVICE)
    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage1")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"找不到第一阶段权重：{args.pre_model}，请先运行 trainstage1.py。")
    print("load stage1 model:", args.pre_model)
    model.load_state_dict(torch.load(args.pre_model, map_location='cpu'), strict=False)

    loss_criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3, weight_decay=1e-6)

    os.makedirs(config.save_path, exist_ok=True)
    run_dir = run_utils.reset_run_dir("stage2")
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={"classes": train_dataset.classes, "best_metric": "max_top1_acc"},
    )

    losses = []
    top1_values = []
    top5_values = []
    best_top1 = -1.0
    best_loss = float("inf")
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0
        for batch, (data, target) in enumerate(train_data):
            data, target = data.to(DEVICE), target.to(DEVICE)
            pred = model(data)

            loss = loss_criterion(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_data)
        print("epoch", epoch, "loss:", epoch_loss)
        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage2_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage2 Loss", "loss", run_dir / "stage2_loss.png")

        torch.save(model.state_dict(), config.stage2_latest_model)
        torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage2_latest.pth")

        should_eval = args.eval_interval > 0 and (epoch % args.eval_interval == 0 or epoch == args.max_epoch)
        if should_eval:
            top1, top5 = evaluate(model, eval_data, DEVICE, len(train_dataset.classes))
            top1_values.append(top1)
            top5_values.append(top5)
            run_utils.write_values(run_dir / "stage2_top1_acc.txt", top1_values)
            run_utils.write_values(run_dir / "stage2_top5_acc.txt", top5_values)
            run_utils.plot_curve(top1_values, "Stage2 Top1 Accuracy", "top1 acc (%)", run_dir / "stage2_top1_acc.png")
            run_utils.plot_curve(top5_values, "Stage2 Top5 Accuracy", "top5 acc (%)", run_dir / "stage2_top5_acc.png")
            is_best = top1 > best_top1 or (top1 == best_top1 and epoch_loss < best_loss)
        else:
            top1, top5 = None, None
            is_best = best_top1 < 0 and epoch_loss < best_loss

        if is_best:
            if top1 is not None:
                best_top1 = top1
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.stage2_best_model)
            torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage2_best.pth")
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"best_top1_acc: {best_top1 if best_top1 >= 0 else 'not_evaluated'}",
                    f"best_top5_acc: {top5 if top5 is not None else 'not_evaluated'}",
                    f"weights_path: {config.stage2_best_model}",
                    f"run_checkpoint: {run_dir / 'checkpoints' / 'model_stage2_best.pth'}",
                ],
            )

        if args.save_interval > 0 and epoch % args.save_interval == 0:
            torch.save(model.state_dict(), run_dir / "checkpoints" / f"model_stage2_epoch{epoch}.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SimCLR')
    parser.add_argument('--batch_size', default=200, type=int, help='')
    parser.add_argument('--max_epoch', default=200, type=int, help='')
    parser.add_argument('--pre_model', default=config.stage1_model, type=str, help='第一阶段保存的权重路径')
    parser.add_argument('--num_workers', default=0, type=int, help='Windows 下建议先用 0，确认稳定后再调大')
    parser.add_argument('--save_interval', default=5, type=int, help='每隔多少个 epoch 在 runs/stage2/checkpoints 保存一次模型；0 表示不保存编号 checkpoint')
    parser.add_argument('--eval_interval', default=1, type=int, help='每隔多少个 epoch 评估一次并挑选 best；0 表示只按 loss 保存第一个 best')

    args = parser.parse_args()
    train(args)
