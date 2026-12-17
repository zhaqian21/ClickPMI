# ClickPMI

本项目研究 GUI 点击定位。先用 GUI-Actor 提出候选，再用验证器按原始指令重排。最高分不超过 0.875 时，执行局部放大、自适应缩窗和第二个全图尺度的候选补充。早期的空指令与泛化指令校准保留为独立选项。

## 复现步骤

1. 按[英文说明](README.md)安装环境并获取固定版本的 GUI-Actor、模型权重及数据集。
2. 在仓库根目录运行测试。测试不需要 GPU 和模型权重。
3. 选择数据集和模型，每个实验使用独立输出目录。中断后重复同一命令即可续跑。

```sh
python -m unittest discover -s tests
python -m clickpmi run --dataset pro956 --actor 2B-Qwen2-VL --annotations data/pro/annotations --images data/pro/images --out runs/pro2
python -m clickpmi score --dataset pro956 --annotations data/pro/annotations --out runs/pro2
```

默认使用 GUI-Actor-Verifier-2B。显存不足时可加 `--offload`，定位期间将验证器移到 CPU。切换设备或加载方式后，先核对相同候选的评分。

## 阅读结果

- `base` 对原图前五个候选完整重排。官方提前停止策略需另行评估。
- `local`、`tight` 和 `medium_only` 分别加入首轮局部候选、缩窗候选和第二尺度全图候选。
- `plus1` 至 `plus5` 在缩窗基础上补入不同数量的全图候选。主要观察 `plus3` 相对 `base` 和 `tight` 的增益。
- `summary.csv` 提供准确率、纠正数、改错数及按截图分组的双侧配对检验。`decisions.csv` 提供逐条命中结果。

ScreenSpot-Pro 使用项目筛选的 956 条样本，补点数量曾在这个集合上探索。ScreenSpot-v2 使用全部 1,272 条。OSWorld-G 使用原始指令版全部 564 条，另列 510 条可点击任务。当前方法总是输出点击点，54 条拒绝任务在全量分数中均计错。详见[实验约定](PROTOCOL.md)。

仓库采用 MIT 许可证。模型权重、第三方代码与数据集需分别获取并遵守各自许可。
