# wheeldetect

运行步骤见 [Linux指南](docs/linux.md)，模块细节和训练方法见 [架构说明](docs/architectures.md)。

## 数据放置

数据放在代码目录（当前为project）同级的 `datasets/`：raw保存原始数据，gray8保存处理后的8位BMP。每个实物一个目录：

```text
工作目录/
├─ project/                     wheeldetect项目代码
└─ datasets/
   ├─ raw/                     原始数据
   │  ├─ 23-1/
   │  │  ├─ annotations.json
   │  │  ├─ 1-1-1.bmp ... 1-4-10.bmp
   │  │  ├─ 2-5-1.bmp ... 2-8-10.bmp
   │  │  ├─ preview.jpg         额外JPG，转换时忽略
   │  │  └─ other/              额外子目录，转换时忽略
   │  ├─ 23-2/
   │  └─ A_003/
   └─ gray8/                   转换工具生成；实物编号、BMP名称和框坐标保留
      ├─ 23-1/
      ├─ 23-2/
      ├─ A_003/
      └─ _format_report.json
```

- 整个目录名作为实物编号，支持 `23-1` 等名称。
- 每个实物直接存放JSON和80张BMP：2点位×10旋转位置×4光源。点位2的文件光源5–8映射为实际光源1–4。
- 实物目录内额外的文件夹、JPG和普通说明文件会被忽略。数据集父目录放轮毂子目录。
- 同组四图像素宽高一致，两个点位可用不同尺寸；BMP文件字节数可不同。
- 正式数据至少含3个独立实物，训练集、验证集各含缺陷标注。

**统一流程：raw → gray8 → 索引 → 训练、预测。** 对逐像素R=G=B的24位BMP，提取任一同值通道并保存为8位BMP，像素值、分辨率和框坐标保持一致；每张输出重新读取并逐像素校验。raw保留原样，真实彩色像素触发格式错误。

gray8是标准8位灰度BMP，可用普通图片查看器、画图工具或Pillow打开。转换保留BMP和标注，JSON中仅更新已转换文件的SHA256。运行命令见 [Linux指南](docs/linux.md)，转换细节见 [数据工具](data_tools/README.md)。

## 文件组织

| 路径 | 用途 |
| --- | --- |
| `prepare.py` | 默认读取gray8，检查标注、跨光源合并、按实物划分索引 |
| `train.py` | 训练single、fusion、patent |
| `predict.py` | 读取权重，输出原图旋转框 |
| `evaluate.py` | AP、召回、误报及像素框误差 |
| `configs/` | 三模型参数 |
| `models/single/` | A：单光源检测后取并集 |
| `models/fusion/` | B：四光源轻量融合 |
| `models/patent/` | C：ResNet、光源注意力、差异引导DCNv2 |
| `models/common.py` | 共用卷积块与检测头 |
| `core/` | 数据、几何、损失、训练和推理 |
| `data_tools/` | 检查raw并生成gray8 |
| `data_tools/repair_dimensions.py` | 按BMP修复JSON宽高，备份原文件并汇总状态日志 |
| `docs/` | 运行指南、架构说明及架构图 |
| `data/` | 运行生成的索引 |
| `runs/` | 运行生成的权重、日志、预测 |

## 索引与训练

在代码目录按 [Linux指南](docs/linux.md)运行。先转换raw，再从gray8生成一次索引。三模型共用同一个 `--data data`；训练读取 `train.json`和 `val.json`，测试预测读取 `test.json`。索引的 `data_root`指向gray8绝对路径，BMP保存在gray8。各集合轮毂编号位于 `report.json`的 `split.partitions`。

已有raw索引时，将 `all.json`、`train.json`、`val.json`、`test.json`顶层的 `data_root`改为gray8绝对路径，保留原有实物划分和标注。

训练直接读取 `configs/模型名.json`：100轮、种子42，默认批大小为single的8张、fusion/patent的2组。参数说明、切片规则和随机性控制见 [架构说明](docs/architectures.md#数据划分与随机性约定)。新实验使用新run目录。

## 输出与检查

- `best.pt`：验证AP50最高的权重；`last.pt`：最近完成轮次的续训状态。
- `config.json`：实际配置；`history.jsonl`：训练损失、验证指标及 `unassigned_gt`。
- 训练前检查每个原始框及B/C合并框在至少一张固定切片中完整保留；失败时报告图片、标注索引和坐标。
- 整轮推理检查20组、80张。整组缺失报 `missing_groups`，部分光源缺失报 `incomplete_groups`。
- 成功结果含 `capture_complete: true`及全部20组；`[]`表示已检测、导出阈值下无候选。框单位为像素，角度顺时针、范围 `[-90,90)`、宽≥高。
