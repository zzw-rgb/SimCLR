# SimCLR.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50


# 第一阶段：SimCLR 无监督对比学习阶段
class SimCLRStage1(nn.Module):
    def __init__(self, feature_dim=128):
        super(SimCLRStage1, self).__init__()

        # 用于保存 ResNet50 中除全连接层和最大池化层之外的模块
        self.f = []

        # 遍历 ResNet50 的各个子模块
        for name, module in resnet50().named_children():

            # 修改 ResNet50 的第一层卷积
            # 原始 ResNet50 的 conv1 通常是 kernel_size=7, stride=2, padding=3
            # 这里改成 kernel_size=3, stride=1, padding=1
            # 更适合 CIFAR-10 等小尺寸图像输入
            if name == 'conv1':
                module = nn.Conv2d(
                    3,
                    64,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False
                )

            # 去掉 ResNet50 最后的全连接层 Linear
            # 同时去掉 MaxPool2d，避免小尺寸图像过早下采样
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)

        # 编码器 encoder
        # 将保留下来的 ResNet50 模块组合成一个 Sequential 网络
        self.f = nn.Sequential(*self.f)

        # 投影头 projection head
        # SimCLR 中通常会在 encoder 后接一个 MLP，将特征映射到对比学习空间
        self.g = nn.Sequential(
            # 将 ResNet50 输出的 2048 维特征映射到 512 维
            nn.Linear(2048, 512, bias=False),

            # 对 512 维特征做 Batch Normalization
            nn.BatchNorm1d(512),

            # ReLU 非线性激活
            nn.ReLU(inplace=True),

            # 将 512 维特征映射到最终的 feature_dim 维对比学习表示
            nn.Linear(512, feature_dim, bias=True)
        )

    def forward(self, x):
        # 输入图像经过 encoder，得到高维特征图
        x = self.f(x)

        # 将特征图展平成二维张量
        # shape: [batch_size, 2048]
        feature = torch.flatten(x, start_dim=1)

        # 经过 projection head，得到用于对比学习的低维表示
        out = self.g(feature)

        # 返回两个归一化后的结果：
        # 1. feature：encoder 提取的原始语义特征
        # 2. out：projection head 输出的对比学习特征
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)


# 第二阶段：有监督分类学习阶段
class SimCLRStage2(torch.nn.Module):
    def __init__(self, num_class):
        super(SimCLRStage2, self).__init__()

        # 复用第一阶段 SimCLR 训练得到的 encoder 结构
        # 注意：这里只是重新创建了一个 SimCLRStage1().f
        # 如果要使用第一阶段训练好的权重，需要额外加载 checkpoint
        self.f = SimCLRStage1().f

        # 分类器
        # 将 ResNet50 encoder 输出的 2048 维特征映射到类别数 num_class
        self.fc = nn.Linear(2048, num_class, bias=True)

        # 冻结 encoder 参数
        # 第二阶段只训练最后的分类器 fc
        for param in self.f.parameters():
            param.requires_grad = False

    def forward(self, x):
        # 输入图像经过冻结的 encoder
        x = self.f(x)

        # 将 encoder 输出的特征图展平
        # shape: [batch_size, 2048]
        feature = torch.flatten(x, start_dim=1)

        # 经过分类器，得到分类 logits
        out = self.fc(feature)

        return out


# SimCLR 对比学习损失函数
class Loss(torch.nn.Module):
    def __init__(self):
        super(Loss, self).__init__()

    def forward(self, out_1, out_2, batch_size, temperature=0.5):
        """
        out_1: 第一种数据增强视图得到的特征，shape: [B, D]
        out_2: 第二种数据增强视图得到的特征，shape: [B, D]
        batch_size: 当前 batch 大小 B
        temperature: 温度系数，用于控制相似度分布的平滑程度

        SimCLR 的核心思想：
        同一张图片经过两种不同的数据增强后，得到的两个表示是正样本对；
        batch 中其他图片对应的表示都作为负样本。
        """

        # 将两个增强视图的特征拼接起来
        # out 的 shape: [2 * B, D]
        out = torch.cat([out_1, out_2], dim=0)

        # 计算所有样本之间的相似度矩阵
        # torch.mm(out, out.t()) 得到两两样本之间的点积相似度
        # 再除以 temperature，并取 exp
        # sim_matrix 的 shape: [2 * B, 2 * B]
        sim_matrix = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)

        # 构造 mask，用于去掉相似度矩阵的对角线元素
        # 对角线元素表示样本和自身的相似度，不参与对比损失计算
        mask = (
            torch.ones_like(sim_matrix)
            - torch.eye(2 * batch_size, device=sim_matrix.device)
        ).bool()

        # 根据 mask 去掉对角线元素
        # 每一行剩下 2 * B - 1 个相似度
        # shape: [2 * B, 2 * B - 1]
        sim_matrix = sim_matrix.masked_select(mask).view(2 * batch_size, -1)

        # 计算正样本对之间的相似度
        # out_1[i] 和 out_2[i] 是同一张图片的两个增强版本
        # 因此它们构成正样本对
        # shape: [B]
        pos_sim = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)

        # 每个正样本对会在两个方向上计算：
        # out_1 -> out_2
        # out_2 -> out_1
        # 所以这里将 pos_sim 复制拼接一次
        # shape: [2 * B]
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)

        # 计算 NT-Xent Loss
        # 分子：正样本对相似度
        # 分母：该样本与除自身外所有样本的相似度之和
        # 最后对所有 2B 个样本取平均
        loss = -torch.log(pos_sim / sim_matrix.sum(dim=-1)).mean()

        return loss


if __name__ == "__main__":
    # 打印 ResNet50 的各个子模块名称和结构
    # 用于观察 ResNet50 包含哪些层
    for name, module in resnet50().named_children():
        print(name, module)