from PIL import Image, ImageDraw, ImageFont
import os
import math
import random
import pandas as pd
import numpy as np
import torch
from pypinyin import lazy_pinyin

# from .common_chars import common_chars_3500, common_symbol

# 选择支持中文的字体（请更换为你系统中的字体）
font_path = "tools/font/simsun.ttc"


def random_chinese_char():
    # 随机生成一个汉字的Unicode编码，范围是 \u4e00 到 \u9fff
    # unicode_code = random.randint(0x4e00, 0x62ff)
    # return chr(unicode_code)
    if random.random() < 0.8:
        # 随机生成一个汉字
        return random.choice(common_chars_3500)
    else:
        # 随机生成一个符号
        return random.choice(common_symbol)


class Generator:
    def __init__(self, min_length, max_length, image_size):
        self.min_length = min_length
        self.max_length = max_length
        self.image_size = image_size

    def generate(self):
        # 随机生成文本长度
        num_chars = random.randint(self.min_length, self.max_length)
        # 生成随机中文文本
        text = ''.join(random_chinese_char() for _ in range(num_chars))
        #print(f"Generated text: {text}")
        #print(f"num_char:{num_chars}")
        # 计算矩阵排布大小（√n）
        grid_size = math.ceil(math.sqrt(num_chars)) if num_chars > 0 else 1  # 每行字符数
        #print(f"grid_size:{grid_size}")
        font_size = int(self.image_size / grid_size)  # 计算字体大小
        #print(f"font_size:{font_size}")
        font = ImageFont.truetype(font_path, font_size)
        # 创建灰度图像
        img = Image.new('L', (self.image_size, self.image_size), color=255)
        draw = ImageDraw.Draw(img)
        # 计算每行的文本，并按行排列
        lines = [text[i:i + grid_size] for i in range(0, num_chars, grid_size)]
        # 获取每行的最大宽度和总高度
        line_heights = []
        max_width = 0
        for line in lines:
            text_bbox = draw.textbbox((0, 0), line, font=font)  # 使用 textbbox()
            line_width = text_bbox[2] - text_bbox[0]
            line_height = text_bbox[3] - text_bbox[1]
            line_heights.append(line_height)
            max_width = max(max_width, line_width)
        total_height = sum(line_heights)  # 所有行的总高度
        # 计算起始坐标，使文本居中
        y_offset = (self.image_size - total_height) // 2  # Y方向居中
        x_offset = (self.image_size - max_width) // 2  # X方向居中
        # 在图片上绘制文本
        for line, line_height in zip(lines, line_heights):
            draw.text((x_offset, y_offset), line, font=font, fill=0)
            y_offset += line_height  # 更新Y坐标，绘制下一行

        # 返回文件
        return img


if __name__ == "__main__":
    character = pd.read_csv('chara.csv')
else:
    character = pd.read_csv('tools/chara.csv')

character_list = character['汉字'].tolist()
# 按照读音排序
character_list = sorted(character_list, key=lambda x: lazy_pinyin(x)[0])


def correlated_vectors_gp(n, dim=256, smoothness=5.0, seed=None):
    if seed is not None:
        np.random.seed(seed)
    t = np.linspace(0, 1, n)
    vectors = []
    for d in range(dim):
        noise = np.random.randn(n)
        # 累积平滑噪声，形成平滑曲线
        smooth = np.convolve(noise, np.ones(int(smoothness)), 'same') / smoothness
        smooth = smooth / np.max(np.abs(smooth))  # 归一化到 [-1, 1]
        vectors.append(smooth)
    return np.stack(vectors, axis=1).astype(np.float32)


char_vectors = correlated_vectors_gp(len(character_list), dim=64)


# 返回一个64个随机字符组成的张量, 以及对应的字符串
# 大小为 (1, 64, 64, 1)
def get_char_vector(vector):
    """
    输入一个形状为 (64,) 的向量，返回与之最相似的字符
    """
    vector = vector.cpu().detach().numpy().squeeze(0)
    # 计算与所有字符向量的欧氏距离
    distances = np.linalg.norm(char_vectors - vector, axis=1)
    # 找到距离最小的字符索引
    min_index = np.argmin(distances)
    return character_list[min_index]


def generate_random_char_tensor():
    selected_chars = random.sample(character_list, 64)
    indices = [character_list.index(c) for c in selected_chars]
    vectors = char_vectors[indices]  # (64, 64)
    tensor = torch.tensor(vectors, dtype=torch.float).unsqueeze(0)  # (1, 64, 64, 1)
    selected_string = ''.join(selected_chars)
    return tensor, selected_string

def generate_fixed_char_tensor(fixed_string):
    selected_chars = list(fixed_string)
    indices = [character_list.index(c) for c in selected_chars]
    vectors = char_vectors[indices]  # (64, 64)
    tensor = torch.tensor(vectors, dtype=torch.float).unsqueeze(0)  # (1, 64, 64, 1)
    return tensor, fixed_string


def post_process(pred):
    ret = []
    for b in range(pred.shape[0]):
        chars = []
        for i in range(pred.shape[2]):
            chars.append(get_char_vector(pred[b, :, i, :]))
        chars = ''.join(chars)
    ret.append(chars)
    return pred, ret


if __name__ == "__main__":
    pred, string = generate_random_char_tensor()
    chars = []
    pred = pred.unsqueeze(0)
    for i in range(pred.shape[2]):
        chars.append(get_char_vector(pred[0, :, i, :]))
    chars = ''.join(chars)
    print(string)
    print(chars)
