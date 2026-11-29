# 轮毂缺陷检测

只需要按顺序使用四个入口：**准备数据 → 训练 → 预测 → 评估**。无需安装本项目包，在本目录执行 `python xxx.py` 即可。

## 原始数据必须放在哪里

**统一推荐：放在 `project` 同级的 `datasets/raw/`，一个实物轮毂一个文件夹。**

本机路径为 `C:\Users\HY\Desktop\轮毂代码\datasets\raw`。目录组织如下：

```text
轮毂代码/
├─ project/                     代码；以下所有运行命令都在这里执行
├─ datasets/
│  ├─ raw/                      原始数据，只读保留
│  │  ├─ 23-1/                 一个独立实物；23-1可作为轮毂编号
│  │  │  ├─ annotations.json
│  │  │  ├─ 1-1-1.bmp ... 1-4-10.bmp
│  │  │  └─ 2-5-1.bmp ... 2-8-10.bmp
│  │  ├─ 23-2/                 另一个独立实物，内部结构相同
│  │  └─ A_003/                第三个实物，内部结构相同
│  └─ gray8/                   转换命令新建；不覆盖raw
└─ 相关资料/                    参考资料与当前仅两张图的不完整示例
```

轮毂编号允许 `23-1`、`A_003` 等，程序把整个目录名当作编号，不拆分其中的连字符。建议字母、数字、`-`、`_`；同一实物重复采集不得换编号后跨训练/验证/测试集。

每个轮毂的 `annotations.json` 和80张BMP必须**直接同层存放**，不要再分点位/光源子目录，不要把多个轮毂的图混在一个目录。图片文件名仍严格遵守采集命名，第二点位用光源编号5–8。原始数据若已放在其他磁盘也可以，只需修改命令的 `--source` 和 `--data-root`，内部组织不变。

**不要把原始BMP放进 `project/data/`：这里用于自动生成索引。`project/runs/`只放训练结果。**

## 文件组织

```text
project/
├─ README.md                 本说明：先看这里
├─ requirements.txt          Python依赖
├─ prepare.py                检查标注、四光源标签合并、按实物划分数据
├─ train.py                  训练入口，选择single / fusion / patent
├─ predict.py                预测入口，自动读取权重中的网络类型
├─ evaluate.py               评估入口，三套网络使用相同指标
├─ data_tools/
│  ├─ check_convert.py       格式检查、无损转换到新数据集（不覆盖）
│  └─ README.md              数据检查与转换的具体用法
├─ configs/
│  ├─ single.json            单光源模型的训练参数
│  ├─ fusion.json            四光源融合基线的训练参数
│  └─ patent.json            专利版的训练参数
├─ models/
│  ├─ __init__.py            根据模型名称创建网络
│  ├─ common.py              共同卷积块和旋转框检测头
│  ├─ single/model.py        A：单图检测，四光源结果取并集
│  ├─ fusion/model.py        B：四光源轻量融合基线
│  └─ patent/                C：专利版
│     ├─ model.py            连接完整网络
│     ├─ resnet.py           ResNet-18编码器
│     ├─ attention.py        共性/差异及Q/K/V光源注意力
│     └─ deform.py           差异引导的真实DCNv2
├─ core/                     三套模型共用的处理代码，通常不用改
│  ├─ __init__.py            固定类别顺序
│  ├─ annotations.py         标注读取、检查、合并、实物划分
│  ├─ data.py                切片、图像读取、同步增强、Dataset
│  ├─ images.py              统一BMP解码与无损灰度提取
│  ├─ geometry.py            旋转框几何、IoU、NMS
│  ├─ loss.py                分类与旋转框损失
│  ├─ engine.py              实际训练循环、验证、保存权重
│  ├─ inference.py           切片预测、原图坐标恢复、绘图
│  └─ evaluation.py          召回率、误报、AP及像素尺寸误差
└─ docs/
   ├─ architectures.md       三套网络的详细结构、公式、尺寸
   └─ figures/               3张总架构图和2张专利模块图（PNG）
```

`data/`和`runs/`由运行命令生成：前者保存数据索引，后者保存权重、日志和预测结果。原始图片可以放在项目外，不需要复制进来。三个模型的代码各在一个文件夹，训练、数据和评估代码共用。

平时主要改 `configs/对应模型.json` 中的训练轮数、批大小和学习率。研究网络结构时再看 `models/`；详细结构和架构图见 [网络说明](docs/architectures.md)。

## 1 安装依赖

Python 3.10以上。在训练机上安装与本机CPU/CUDA环境匹配的PyTorch和torchvision，然后执行：

```powershell
python -m pip install -r requirements.txt
```

专利模型需要torchvision中的DCNv2算子。没有前端、模型注册框架或项目打包步骤。

## 2 准备数据

一轮毂80张，组成20个四光源组。第二点位文件光源5–8映射为实际光源1–4。同组四图应基本像素对齐，像素宽高一致；不同点位可不同。BMP的文件字节数不要求相同。

读取支持8位灰度BMP，以及R/G/B全图完全相同的24位RGB等灰度存储，统一无损提取为8位单通道。真正的彩色图会明确报错，不静默丢弃颜色。你提供的两张样例正是24位存储的灰度图，像素尺寸分别为5120×5120和4024×3036，已验证读取和混合批次切片。

建议先用独立工具检查全部图片，必要时转换到新目录，再准备训练索引：

```powershell
python data_tools/check_convert.py --source ../datasets/raw --report ../datasets/format_report.json
python data_tools/check_convert.py --source ../datasets/raw --output ../datasets/gray8
```

第一条只检查，第二条才转换；两个命令都不修改原始图片。输出目录须不存在，框坐标不变。详细规则与不完整示例处理见 [数据工具说明](data_tools/README.md)。确认新数据集完整后，再生成索引；若不转换，也可将下一条的 `--data-root` 改为 `../datasets/raw`。

```powershell
python prepare.py --data-root ../datasets/gray8 --output data --preview 2
```

生成 `data/train.json`、`val.json`、`test.json`、`all.json` 和 `report.json`。`--preview 2`另外保存前两组标注复核图：青色是单光源原标注，红色是组级候选。

三套模型必须使用同一份数据划分；划分按独立实物，不能按照片随机拆分。至少三个实物才能分三集，但这不代表已经有足够训练数据。输出目录已存在索引时会拒绝覆盖，防止误改实验划分。

目前示例有两个轮毂的JSON，但仅提供两张BMP，可先仅检查标注，不生成训练划分：

```powershell
python prepare.py --data-root "../相关资料/文件组织示例" --output data_example --metadata-only
```

组级标签保留任一光源可见的缺陷。跨光源同一缺陷依靠保守几何关联，来源框会保留；没有实例ID时仍须抽查。`pending`不当作正常背景，缺图或标注结构错误会阻止正式数据准备。

当前两张样例的8位转换结果保留在project同级的 `数据集_8位示例/`，检查报告是其中的 `_format_report.json`。原图和原标注未覆盖，输出框坐标不变；由于仍缺158张图片，报告明确标记为不完整，不能直接用于训练。

## 3 训练

```powershell
python train.py --model single --data data --output runs/single --device cuda
python train.py --model fusion --data data --output runs/fusion --device cuda
python train.py --model patent --data data --output runs/patent --device cuda
```

每次只训练指定模型，默认读取 `configs/模型名.json`。没有GPU时可用 `--device cpu`检查小样本链路。权重、日志和实际参数保存在对应run目录；`best.pt`按验证集组级AP50选择，`last.pt`用于续训。

```powershell
python train.py --model patent --data data --output runs/patent --device cuda --resume runs/patent/last.pt
```

新训练请使用新run目录。恢复要求配置和数据一致。默认原像素1024切片、256重叠，尽量保留微小缺陷；显存不足先降低批大小。A/B约0.09M参数，专利版约12M参数，不能假设三者显存与耗时相同。

**切片训练规则：完整框作为正样本，边缘截断框只作忽略区域，不改成小框，也不当正常背景。** 训练开始前，逐一检查原始四张图的每个标注是否至少完整出现在一张固定切片中；B/C还检查实际使用的合并框。按旋转框四个顶点判断，补零区域不算有效图像。若存在始终被截断的框，立即报错并列出组、来源图片、标注索引（从0开始）和框坐标，阻止训练。请核对标注或手动调整配置中的切片大小、重叠，再重新运行；程序不会自动补窗。

窗口切片用于保留原图微小缺陷的像素尺度并控制显存，代价是更多计算和较少的全图上下文。1024/256是当前初始配置，需要用真实数据验证效果和速度。完整的架构、监督和训练方法见 [网络与训练说明](docs/architectures.md)。

## 4 预测和评估

对测试集预测：

```powershell
python predict.py --checkpoint runs/patent/best.pt --data data/test.json --output runs/patent/predictions.json --device cuda --visualize runs/patent/images
python evaluate.py --data data/test.json --predictions runs/patent/predictions.json --output runs/patent/metrics.json
```

不需要标注的生产推理，改为指定BMP文件夹：

```powershell
python predict.py --checkpoint runs/patent/best.pt --images ../datasets/gray8/23-1 --output predictions.json --device cuda
```

权重会自动选择对应网络，A/B使用相同命令。输出按“轮毂/点位-旋转位置”分组，框中心、长宽和角度均已恢复至原图；角度顺时针，宽≥高，范围为 `[-90,90)`。一组有任一光源检出就保留候选，不要求多光源投票。

**整轮推理必须齐全：每个轮毂2个点位×10个旋转位置，共20组、80张BMP。** `--images`和`--data`都在模型推理前检查完整清单及文件是否存在：整组缺失列为 `missing_groups`，组内缺少部分光源列为 `incomplete_groups`，同时列出对应图片。缺失时停止，不生成或更新预测JSON；已有的旧结果不会自动删除，请勿当作本次结果。

成功输出含 `capture_complete: true`，每个轮毂保留全部20个组的结果键。某组为 `[]` 表示**该组已运行检测，在导出阈值下没有候选框**，并不保证没有真实缺陷。缺图区域属于“未检测”，不能用空列表表示。整轮入口不接受局部组；仅对一组四图调用的底层接口 `core.inference.predict_group`不代表完成整轮检测。

评估包括各类召回率、精确率、旋转AP、每组误报和像素框误差。无正常组时正常组误报率为null。像素框尺寸不是毫米测量值。操作阈值在验证集选择，再固定到测试集；可用 `--score` 调整预测导出或评估阈值。

## 验证范围

已在CPU环境验证数据准备、BMP存储差异、无损转换与不覆盖、三模型训练/保存/重载、原图坐标推理、评估及中断续训。训练回归使用合成小图和缩小通道配置，用于检查流程与数值，不代表默认大图配置的精度、显存或速度。

本轮复核增加了截断框完整覆盖、原始框与合并框分别检查、整组四图全缺、部分缺图、索引漏组、空轮毂目录，以及完整20组零检出结果的验证。现有两份JSON共40组、1142个原图标注和373个合并框，按默认1024/256全部通过几何覆盖检查；这是基于标注坐标的核验，缺失BMP仍需补齐。

验证环境为Python 3.12.14、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu、Pillow 13.0.0。临时测试脚本、合成数据、测试权重和测试依赖在交付前删除。`data_tools`是正式的数据处理工具，保留用于处理你的真实数据；`数据集_8位示例/`是你提供图片的转换结果，保留供检查。

当前提供的图片不足一个完整四光源组，不能伪造为完整训练集。真实召回率、误报率和3090/4060节拍仍需完整BMP数据验证。

当前只输出缺陷旋转框，不做毫米投影、合格判定或整个轮毂的唯一缺陷计数。
