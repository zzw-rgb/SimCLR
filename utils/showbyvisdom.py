# showbyvisdom.py
import numpy as np
import visdom
import os


def show_loss(path, name, step=1):
    with open(path, "r") as f:
        data = f.read()
    data = data.split()
    x = np.linspace(1, len(data) + 1, len(data)) * step
    y = []
    for i in range(len(data)):
        y.append(float(data[i]))

    vis = visdom.Visdom(env='loss')
    vis.line(X=x, Y=y, win=name, opts={'title': name, "xlabel": "epoch", "ylabel": name})


def compare2(path_1, path_2, title="xxx", legends=["a", "b"], x="epoch", step=20):
    with open(path_1, "r") as f:
        data_1 = f.read()
    data_1 = data_1.split()

    with open(path_2, "r") as f:
        data_2 = f.read()
    data_2 = data_2.split()

    x = np.linspace(1, len(data_1) + 1, len(data_1)) * step
    y = []
    for i in range(len(data_1)):
        y.append([float(data_1[i]), float(data_2[i])])

    vis = visdom.Visdom(env='loss')
    vis.line(X=x, Y=y, win="compare",
             opts={"title": "compare " + title, "legend": legends, "xlabel": "epoch", "ylabel": title})


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 直接运行本文件时，把项目根目录加入搜索路径，方便导入 config。
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import config

    # 训练日志统一写在 runs/stage1 和 runs/stage2 目录下。
    show_loss(os.path.join(config.run_path, "stage1", "stage1_loss.txt"), "loss1")
    show_loss(os.path.join(config.run_path, "stage2", "stage2_loss.txt"), "loss2")
    show_loss(os.path.join(config.run_path, "stage2", "stage2_top1_acc.txt"), "acc1")
    show_loss(os.path.join(config.run_path, "stage2", "stage2_top5_acc.txt"), "acc5")

    # compare2("precision1.txt", "precision2.txt", title="precision", step=20)
