# wheeldetect BMP检查与8位另存

在wheeldetect项目根目录执行。原始数据放在 `../datasets/raw/实物编号/`，每个实物直接包含 `annotations.json`和80张BMP。实物目录内多余的文件夹、JPG及普通说明文件会被忽略。

## 检查

```bash
python data_tools/check_convert.py --source ../datasets/raw --report ../datasets/format_report.json
```

检查20组/80张完整清单、组内像素尺寸、通道、BMP位数、损坏文件及标注尺寸，记录各点位分辨率。文件字节数可以不同。报告放在raw之外，已有报告使用新名称保存。

## raw和gray8

| 方式 | 处理 |
| --- | --- |
| 直接读取raw | 8位灰度直接读取；24位灰度在内存中提取单通道，原文件保持原样 |
| 另存gray8 | 将相同灰度像素保存为8位BMP，节省磁盘和读取量 |

24位灰度指逐像素R=G=B。真实彩色像素、损坏文件或同组尺寸冲突会报错。主运行流程直接读取raw。

另存命令：

```bash
python data_tools/check_convert.py --source ../datasets/raw --output ../datasets/gray8
```

输出使用尚不存在的新目录，与输入目录分开。保留轮毂目录、BMP名称及标注坐标；复制JSON，更新已转换文件的SHA256。每张输出重新解码，与输入灰度像素逐项校验。报告位于输出目录的 `_format_report.json`。

`--allow-incomplete`用于只转换已提供的示例图片，缺图记录在报告中，`dataset_complete=false`。正式训练和整轮推理按完整20组/80张检查。现有转换示例位于wheeldetect项目目录同级的 `数据集_8位示例/`。
