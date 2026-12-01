# wheeldetect 数据预处理

在代码目录执行。原始数据放在 `../datasets/raw/实物编号/`，处理后数据放在 `../datasets/gray8/实物编号/`。每个实物直接包含 `annotations.json`和80张BMP。额外文件夹、JPG及普通说明文件会被忽略。

## 修复现有JSON宽高

先退出标注软件，再运行：

```bash
python data_tools/repair_dimensions.py --source ../datasets/raw
```

读取各实物目录内的标注JSON和BMP头部，按真实尺寸修正 `width/height`。审核状态、缺陷框坐标和BMP保持原样，每个修改过的JSON先保留原始备份。

统一日志保存在raw同级的 `dimension_repair_log_时间.json`，备份位于同级 `dimension_repair_backups_时间/`。日志逐条记录实物、JSON、图片、原状态、框数量、原宽高和实际宽高，并按状态汇总修正数量。终端逐文件显示处理结果。修复后继续转换流程。

## 检查并转换

```bash
python data_tools/check_convert.py --source ../datasets/raw --output ../datasets/gray8
```

`--source`为原始数据目录，`--output`为尚不存在的处理数据目录。工具检查20组/80张完整清单、尺寸、通道、BMP位数及标注尺寸，并生成8位灰度BMP。raw保持原样，已有gray8直接沿用。

## raw和gray8

| 方式 | 处理 |
| --- | --- |
| raw | 原始采集文件，保留备份 |
| gray8 | 与原始灰度像素相同的8位BMP，用于建立索引、训练和预测 |

24位灰度指逐像素R=G=B，提取同值通道完整保留灰度像素；分辨率、像素值和标注坐标保持一致。8位BMP可用普通图片查看器打开。真实彩色像素、损坏文件或同组尺寸冲突会报错。

转换后生成索引：

```bash
python prepare.py --data-root ../datasets/gray8 --output data --seed 42
```

转换保留轮毂编号、BMP名称及标注坐标，复制JSON并更新已转换文件的SHA256。每张输出重新解码，与输入灰度像素逐项校验。报告位于 `gray8/_format_report.json`，包含 `pixel_values_unchanged`和 `annotation_coordinates_unchanged`。索引中的 `data_root`指向gray8。

`--allow-incomplete`用于只转换已提供的示例图片，缺图记录在报告中，`dataset_complete=false`。正式训练和整轮推理按完整20组/80张检查。现有转换示例位于wheeldetect项目目录同级的 `数据集_8位示例/`。
