# CharStego: 基于RoSteALS的汉字隐写程序

本项目是基于 [RoSteALS: Robust Steganography using Autoencoder Latent Space](https://arxiv.org/abs/2304.03400) 的一个汉字隐写程序实现。RoSteALS 提供了一种在图像中鲁棒地隐藏秘密信息的方法，本项目在此基础上进行了修改，以支持汉字作为隐写内容。

## 原项目引用

本项目大量借鉴了 RoSteALS 的核心思想和部分代码结构。感谢原作者的杰出工作！

```
@InProceedings{bui2023rosteals,
  title={RoSteALS: Robust Steganography using Autoencoder Latent Space},
  author={Bui, Tu and Agarwal, Shruti and Yu, Ning and Collomosse, John},
  booktitle = {Proc. CVPR WMF},
  year={2023}
}
```

## 快速开始

### 模型下载

（待补充）

### 汉字隐写示例

要将汉字秘密文本嵌入到图像中，请运行：

```bash
python inference.py --config path/to/config --weight path/to/weight --secret "你好世界" --cover examples/monalisa.jpg --output examples/monalisa_secrets.png
```

## 训练您自己的模型

### 数据准备

您需要提供图像目录的路径以及包含所有训练图像相对路径的列表。这些路径在 `models/VQ4_mir.yaml` 中配置。

为了复现我们的模型，您可以从 [MIRFlickR 数据集](https://press.liacs.nl/mirflickr/mirflickr1m.v3b/images0.zip) 下载数据。我们仅使用了 10 万张图像，因此下载第一个 tar 文件即可。训练和验证列表分别位于 `prep_data/mir_train2.csv` 和 `prep_data/mir_val2.csv`。

### 模型训练

```bash
python train.py --config path/to/config --max_image_weight_ratio 10 --batch_size 4 -o saved_models
```

其中 `batch_size=4` 足以适应 12GB GPU；调整 `max_image_weight_ratio` 参数可以控制隐写质量和秘密恢复性能之间的权衡（值越低，隐写质量越低但秘密恢复性能越高，详情请参阅我们的论文图 8）。

请注意，所有图像在训练期间都会被调整为 256x256（以匹配 vq-f4 自动编码器），但我们的推理脚本支持任意分辨率的嵌入。

## 致谢

本项目的代码受到了 [Stable Diffusion](https://github.com/CompVis/stable-diffusion) 和 [ControlNet](https://github.com/lllyasviel/ControlNet) 的启发。
