# wheeldetect Linux运行指南

环境：Ubuntu 22.04/24.04、Conda、NVIDIA显卡和驱动；CUDA 12.6包建议配合560.35.05或更新的驱动。

按当前部署，代码位于 `~/wheeldetect/project`，原始数据位于 `~/wheeldetect/datasets/raw/实物编号/`，处理后的数据位于 `~/wheeldetect/datasets/gray8/实物编号/`。每个实物直接包含 `annotations.json`和80张BMP；额外JPG、子文件夹会被忽略。数据结构见 [README](../README.md#数据放置)。

`$HOME`表示Linux用户主目录。进入wheeldetect项目根目录后，`../`指项目的上一级；以下数据和输出路径都以项目根目录为起点。

## 1. 创建环境，安装依赖

用途：建立独立Python环境，安装配套的GPU版PyTorch及项目依赖。

```bash
conda create -n wheeldetect python=3.11 pip -y
conda activate wheeldetect
cd "$HOME/wheeldetect/project"
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi
```

| 命令或参数 | 含义 |
| --- | --- |
| `conda create -n wheeldetect` | 新建名为wheeldetect的环境 |
| `python=3.11 pip -y` | 安装Python 3.11及pip，自动确认安装 |
| `conda activate wheeldetect` | 当前终端切换到该环境 |
| `cd "$HOME/wheeldetect/project"` | 进入项目根目录 |
| `python -m pip` | 使用当前Python环境中的pip |
| `--upgrade pip` | 更新该环境内的pip |
| `torch==2.7.1 torchvision==0.22.1` | 安装指定版本的两个包 |
| `--index-url .../cu126` | 从PyTorch官方CUDA 12.6包仓库下载 |
| `-r requirements.txt` | 按项目依赖文件安装其余依赖 |
| `pip check`、`nvidia-smi` | 分别检查依赖关系、显示显卡与驱动 |

**文件变化：** 新建Conda环境并安装包，写入Conda/pip缓存；项目的代码、配置和 `requirements.txt`保持原样。激活环境、切换目录和查询命令只影响当前终端状态或输出信息。

[PyTorch官方版本配对](https://pytorch.org/get-started/previous-versions/)。检查GPU和DCNv2前向、反向：

```bash
python - <<'PY'
import torch
from torchvision.ops import deform_conv2d
assert torch.cuda.is_available(), "请检查NVIDIA驱动和CUDA版PyTorch"
x = torch.randn(1, 1, 8, 8, device="cuda", requires_grad=True)
offset = torch.zeros(1, 18, 8, 8, device="cuda")
weight = torch.ones(1, 1, 3, 3, device="cuda")
mask = torch.ones(1, 9, 8, 8, device="cuda")
deform_conv2d(x, offset, weight, padding=(1, 1), mask=mask).mean().backward()
torch.cuda.synchronize()
print(torch.cuda.get_device_name(0), "DCNv2 OK")
PY
```

`python -`从终端读取Python代码；`<<'PY'`至结尾 `PY`之间为代码正文。该检查使用GPU内存并向终端输出结果，项目目录内无输出文件。

## 2. 检查raw并生成gray8

用途：核对20组/80张清单、尺寸和通道，将灰度内容无损另存为8位BMP。raw保持原样，gray8中的图像可直接打开查看。

```bash
python data_tools/check_convert.py --source ../datasets/raw --output ../datasets/gray8
```

| 参数 | 含义 |
| --- | --- |
| `--source` | 原始数据目录，读取其中的BMP和标注 |
| `--output` | 新建的8位处理数据目录 |

**生成：** `datasets/gray8/实物编号/`下的80张8位BMP和 `annotations.json`，以及 `gray8/_format_report.json`。BMP名称、像素尺寸和框坐标保持一致，每张输出逐像素校验；标注JSON仅更新已转换文件的SHA256。gray8由工具新建，已有处理数据直接沿用。

## 3. 生成索引

用途：从gray8按实物划分训练、验证和测试集。至少3个实物，训练和验证各含缺陷标注。

```bash
python prepare.py --data-root ../datasets/gray8 --output data --seed 42
```

| 参数 | 含义 |
| --- | --- |
| `--data-root` | 处理数据父目录，默认项目同级的datasets/gray8 |
| `--output` | 索引输出目录 |
| `--seed 42` | 实物划分的随机种子，训练种子另由模型配置设置 |

**生成：** `data/train.json`、`val.json`、`test.json`分别保存三集索引；`all.json`保存全量索引；`report.json`保存检查统计及各集合轮毂编号。索引中的 `data_root`为gray8绝对路径，训练和测试预测按此路径读图。本步骤执行一次，三个模型共用索引；已有索引时保留并退出。

已有raw索引时，只将 `all.json`、`train.json`、`val.json`、`test.json`顶层 `data_root`更新为gray8绝对路径，原划分和标注保留。

## 4. 训练三个模型

用途：使用同一划分依次训练三套网络，各自保存权重和日志。

```bash
python -u train.py --model single --data data --output runs/single --device cuda
python -u train.py --model fusion --data data --output runs/fusion --device cuda
python -u train.py --model patent --data data --output runs/patent --device cuda
```

默认读取 `configs/模型名.json`，训练100轮。`best.pt`为验证AP50最高的权重，`last.pt`为最近完成轮次的续训状态。新实验使用新run目录。

| 参数 | 含义 |
| --- | --- |
| `python -u` | 即时输出训练日志 |
| `--model` | 选择single、fusion或patent及其默认配置 |
| `--data data` | 从data目录读取 `train.json`和 `val.json` |
| `--output` | 本次模型的权重和日志目录 |
| `--device cuda` | 使用GPU计算 |

**生成和更新：** 每个 `runs/模型名/`内写入 `config.json`配置快照；每轮向 `history.jsonl`追加记录，更新 `last.pt`，验证AP50提高时更新 `best.pt`。保存权重时短暂写入 `last.tmp`、`best.tmp`，成功后替换对应pt文件。gray8、data索引和configs保持原样。新训练遇到已有结果的run目录时保留并退出。

## 5. 测试集预测与评估

用途：用各模型最优权重检测同一测试集，再计算AP、召回和误报指标。

```bash
for model in single fusion patent; do
    python predict.py --checkpoint "runs/$model/best.pt" --data data/test.json --output "runs/$model/predictions.json" --device cuda
    python evaluate.py --data data/test.json --predictions "runs/$model/predictions.json" --output "runs/$model/metrics.json"
done
```

预测结果为原图像素坐标旋转框，指标保存在各run的 `metrics.json`。

| 命令或参数 | 含义 |
| --- | --- |
| `for model in ...; do ... done` | 依次把 `$model`替换为三个模型名，执行预测与评估 |
| `--checkpoint` | 读取训练权重及其中保存的网络配置 |
| `--data data/test.json` | 读取测试索引；这里指定JSON文件，训练时指定索引目录 |
| `--predictions` | 评估程序读取的预测JSON |
| `--output` | 分别指定预测JSON和指标JSON的保存路径 |
| `--device cuda` | 预测使用GPU；指标计算使用CPU |

**生成和更新：** 各run的 `predictions.json`保存旋转框、类别、分数及耗时，`metrics.json`保存评估指标。重复运行更新同名JSON，权重和索引保持原样。默认评估分数阈值0.25、旋转IoU阈值0.5。

## 6. 检测新轮毂

用途：使用训练好的fusion模型检测新实物。将其80张原始BMP放在 `../datasets/new_wheels/24-1/`，先生成处理数据，再检测。

```bash
python data_tools/check_convert.py --source ../datasets/new_wheels/24-1 --output ../datasets/gray8_new
python predict.py --checkpoint runs/fusion/best.pt --images ../datasets/gray8_new/24-1 --output runs/fusion/wheel_24-1.json --device cuda
```

转换命令的 `--source`为新实物原图目录，`--output`为新处理数据父目录。预测的 `--images`指向处理后的 `gray8_new/24-1`，从8位BMP建立采集清单。`--checkpoint`、`--output`、`--device`含义同上。

**生成和更新：** `datasets/gray8_new/24-1/`保存新轮毂的8位BMP，`gray8_new/_format_report.json`保存转换校验；`runs/fusion/wheel_24-1.json`保存20组检测结果。已有同名预测JSON会更新。原图和训练权重保持原样。`[]`表示该组已检测、导出阈值下无候选。

每次打开新终端先激活 `wheeldetect`并进入项目根目录。Python导入模块时可能生成 `__pycache__/`，项目的 `.gitignore`已忽略该缓存及 `data/`、`runs/`。
