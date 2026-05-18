from torchvision.datasets import ImageFolder


class PreDataset(ImageFolder):
    """给 SimCLR 第一阶段返回同一张图片的两种随机增强视图。"""

    def __getitem__(self, item):
        path, target = self.samples[item]
        img = self.loader(path)

        if self.transform is not None:
            imgL = self.transform(img)
            imgR = self.transform(img)
        else:
            # 没有传 transform 时仍返回两份原图，便于快速调试数据读取。
            imgL, imgR = img, img

        if self.target_transform is not None:
            target = self.target_transform(target)

        return imgL, imgR, target


if __name__=="__main__":
    import sys
    from pathlib import Path

    # 直接运行本文件时，把项目根目录加入搜索路径，方便导入 config。
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import config
    train_data = PreDataset(root=config.train_data_path, transform=config.train_transform)
    imgL, imgR, target = train_data[0]
    print("样本数量:", len(train_data))
    print("类别:", train_data.classes)
    print("左视图:", tuple(imgL.shape), "右视图:", tuple(imgR.shape), "标签:", target)
