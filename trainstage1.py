import argparse
import os

import torch

import config
from model import SimCLR
from utils import loaddataset
from utils import run_utils


# 第一阶段：无监督对比学习，训练 encoder 和 projection head。
def train(args):
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:" + str(config.gpu_name))
        # 输入尺寸固定为 32x32，开启 benchmark 可以让 cuDNN 选择更快的卷积算法。
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current device:", DEVICE)

    train_dataset = loaddataset.PreDataset(root=config.train_data_path, transform=config.train_transform)
    train_data = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
    )
    if len(train_data) == 0:
        raise ValueError("batch_size 大于训练集图片数，请调小 --batch_size。")

    model = SimCLR.SimCLRStage1().to(DEVICE)
    lossLR = SimCLR.Loss().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)

    os.makedirs(config.save_path, exist_ok=True)
    run_dir = run_utils.reset_run_dir("stage1")
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={"classes": train_dataset.classes, "best_metric": "min_loss"},
    )

    losses = []
    best_loss = float("inf")
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0
        for batch, (imgL, imgR, labels) in enumerate(train_data):
            imgL, imgR, labels = imgL.to(DEVICE), imgR.to(DEVICE), labels.to(DEVICE)

            _, pre_L = model(imgL)
            _, pre_R = model(imgR)

            # 使用当前 batch 的真实大小，避免最后一个 batch 或小数据集时维度不一致。
            loss = lossLR(pre_L, pre_R, imgL.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print("epoch", epoch, "batch", batch, "loss:", loss.detach().item())
            total_loss += loss.detach().item()

        epoch_loss = total_loss / len(train_data)
        print("epoch loss:", epoch_loss)

        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage1_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage1 Loss", "loss", run_dir / "stage1_loss.png")

        # weights keeps the latest and the best model for the current training run.
        torch.save(model.state_dict(), config.stage1_latest_model)
        torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage1_latest.pth")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.stage1_best_model)
            torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage1_best.pth")
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"weights_path: {config.stage1_best_model}",
                    f"run_checkpoint: {run_dir / 'checkpoints' / 'model_stage1_best.pth'}",
                ],
            )

        if args.save_interval > 0 and epoch % args.save_interval == 0:
            torch.save(model.state_dict(), run_dir / "checkpoints" / f"model_stage1_epoch{epoch}.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SimCLR')
    parser.add_argument('--batch_size', default=200, type=int, help='')
    parser.add_argument('--max_epoch', default=1000, type=int, help='')
    parser.add_argument('--num_workers', default=0, type=int, help='Windows 下建议先用 0，确认稳定后再调大')
    parser.add_argument('--save_interval', default=5, type=int, help='每隔多少个 epoch 在 runs/stage1/checkpoints 保存一次模型；0 表示不保存编号 checkpoint')

    args = parser.parse_args()
    train(args)
