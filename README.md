# 基于 JAAD 的行人起步预测

对当前标注为站立的行人，预测未来 15 帧内是否至少有一帧标注为行走。当前动作决定样本是否入选，未来动作仅用于生成标签。跳过目标动作缺失或含义不明确的窗口。

逻辑回归按类别频率加权，输入包括标注框的位置和尺寸、过去 15 帧与 5 帧内的变化量及其绝对值。选择使验证集起步类别 F1 最高的阈值。模型分数未经概率校准。

训练、验证和测试集分别有 78、11 和 55 个起步窗口。测试集精确率为 21.3%，约五次报警中有四次误报。后续可先检查相机运动和标注框抖动的影响。

## 复现实验

使用 Python 3.10 或更高版本。准备好 [JAAD 数据集](https://github.com/ykotseruba/JAAD) 的 `annotations/video_*.xml` 和 `split_ids/default/{train,val,test}.txt`，将下方路径替换为数据集根目录。运行时只读取标注和划分文件。

```sh
python -m pip install numpy
python benchmark.py /path/to/JAAD
```

## 本地评测结果

```text
train 600
val 64
test 379
positive counts 78 11 55
validation threshold 0.51
always positive test F1 0.253 precision 0.145 recall 1.000
logistic test F1 0.297 precision 0.213 recall 0.491
```

按默认视频列表划分训练集、验证集和测试集，标准化参数仅从训练集估计。每条轨迹按 15 帧步长截取连续 31 帧，跳过缺帧或目标出画的窗口，保留遮挡标注。相邻窗口存在重叠，较长轨迹贡献的样本更多。结果反映该采样方式下使用人工标注框的表现。
