# ================= 解决中文乱码的核心配置 =================
import sys
import io
import json  
#  强制stdout/stderr（日志输出流）使用UTF-8编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
# ================= 解决中文乱码的核心配置 =================
import os
import shutil
import yaml
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from typing import Dict, List, Tuple
from tqdm import tqdm
import re
from datetime import datetime

# 导入模型定义和工具函数
from nets.deeplabv3_plus import DeepLab
from utils.utils import cvtColor, preprocess_input, resize_image


# -------------------------- 1. 配置读取函数 --------------------------
def read_config(config_path: str) -> Dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        required_sections = ["dataset", "model", "train"]
        for section in required_sections:
            if section not in config:
                raise KeyError(f"配置文件缺少必要章节：{section}")

        # 数据集配置校验
        dataset_img_keys = ["train_images", "val_images", "test_images"]
        for key in dataset_img_keys:
            if key not in config["dataset"] or not config["dataset"][key]:
                raise KeyError(f"dataset章节缺少/为空：{key}")

        # 模型配置校验（classes_color的存在性、格式、数量校验）
        model_config = config["model"]
        model_keys = [
            "input_shape", "num_classes", "backbone",
            "downsample_factor", "classes_color"
        ]
        for key in model_keys:
            if key not in model_config:
                raise KeyError(f"model章节缺少：{key}")

        # 校验classes_color格式：必须是列表，且长度与num_classes一致
        if not isinstance(model_config["classes_color"], list):
            raise ValueError(f"model章节的classes_color必须是列表，当前类型：{type(model_config['classes_color'])}")
        if len(model_config["classes_color"]) != model_config["num_classes"]:
            raise ValueError(
                f"model章节中classes_color数量（{len(model_config['classes_color'])}）"
                f"与num_classes（{model_config['num_classes']}）不匹配，请检查配置文件"
            )

        # 校验每个颜色：必须是三元组（列表/元组），且每个值为0-255的整数
        for color_idx, color in enumerate(model_config["classes_color"]):
            if not isinstance(color, (list, tuple)) or len(color) != 3:
                raise ValueError(
                    f"model章节classes_color第{color_idx}个颜色（{color}）"
                    "必须是长度为3的列表或元组（如(0,0,0)）"
                )
            for channel_idx, channel_val in enumerate(color):
                if not isinstance(channel_val, int) or channel_val < 0 or channel_val > 255:
                    raise ValueError(
                        f"model章节classes_color第{color_idx}个颜色的第{channel_idx}个通道值（{channel_val}）"
                        "必须是0-255的整数"
                    )

        # 训练配置校验
        if "save_dir" not in config["train"] or not config["train"]["save_dir"]:
            raise KeyError("train章节缺少/为空：save_dir")

        # 推理控制参数校验
        inference_keys = ["train_inference", "val_inference", "test_inference"]
        for key in inference_keys:
            if key not in config:
                raise KeyError(f"配置文件缺少推理控制参数：{key}")
            if config[key] not in (0, 1):
                raise ValueError(f"{key}必须为0或1，当前值：{config[key]}")

        return config
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件YAML格式错误：{str(e)}")


# -------------------------- 2. 找到最新时间戳的模型文件夹 --------------------------
def get_latest_exp_dir(save_dir: str) -> str:
    if not os.path.exists(save_dir):
        raise NotADirectoryError(f"模型保存根目录不存在：{save_dir}")

    exp_dir_pattern = re.compile(r"^exp_(\d{8})_(\d{6})$")
    exp_dirs = []

    for dir_name in os.listdir(save_dir):
        dir_path = os.path.join(save_dir, dir_name)
        if os.path.isdir(dir_path) and exp_dir_pattern.match(dir_name):
            time_str = dir_name.replace("exp_", "")
            try:
                exp_time = datetime.strptime(time_str, "%Y%m%d_%H%M%S")
                exp_dirs.append((exp_time, dir_path))
            except ValueError:
                continue

    if not exp_dirs:
        raise FileNotFoundError(f"在{save_dir}下未找到格式为exp_YYYYMMDD_HHMMSS的实验文件夹")

    exp_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_exp_dir = exp_dirs[0][1]
    print(f"找到最新实验文件夹：{latest_exp_dir}")
    return latest_exp_dir


# -------------------------- 3. 加载最新模型 --------------------------
def load_latest_model(exp_dir: str, model_config: Dict, use_cuda: bool) -> nn.Module:
    weights_dir = os.path.join(exp_dir, "weights")
    model_path = os.path.join(weights_dir, "best_epoch_weights.pth")

    if not os.path.exists(weights_dir):
        raise NotADirectoryError(f"权重文件夹不存在：{weights_dir}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未在{weights_dir}下找到best_epoch_weights.pth")

    net = DeepLab(
        num_classes=model_config["num_classes"],
        backbone=model_config["backbone"],
        downsample_factor=model_config["downsample_factor"],
        pretrained=False
    )

    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
    net.load_state_dict(torch.load(model_path, map_location=device))
    net = net.eval()

    if use_cuda and torch.cuda.is_available():
        net = nn.DataParallel(net)
        net = net.cuda()
        print(f"使用GPU推理（设备：{torch.cuda.get_device_name(0)}）")
    else:
        print("使用CPU推理")

    print(f"成功加载模型：{model_path}")
    return net


# -------------------------- 5. 单张图片推理 --------------------------
def infer_single_image(
        image_path: str,
        net: nn.Module,
        input_shape: List[int],
        num_classes: int,
        class_colors: List[tuple],
        use_cuda: bool
) -> Tuple[Image.Image, Image.Image, float]:  
    """返回：
    1. 可视化图像（RGB模式，后续保存为JPG）
    2. 原始分割掩码（P模式，后续保存为PNG）
    3. 推理耗时
    """
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise IOError(f"读取图片失败：{image_path}，错误：{str(e)}")

    old_img = image.copy()
    original_h, original_w = image.size[1], image.size[0]

    # 预处理
    image_data, nw, nh = resize_image(image, (input_shape[1], input_shape[0]))
    image_data = np.array(image_data, np.float32)
    image_data = preprocess_input(image_data)
    image_data = np.transpose(image_data, (2, 0, 1))
    image_data = np.expand_dims(image_data, axis=0)

    with torch.no_grad():
        tensor_img = torch.from_numpy(image_data)
        if use_cuda and torch.cuda.is_available():
            tensor_img = tensor_img.cuda()

        # ========== 计算分推理耗时 ==========
        start_time = datetime.now()  
        pr = net(tensor_img)[0]  
        pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()  # 概率归一化
        pr = pr[
             int((input_shape[0] - nh) // 2): int((input_shape[0] - nh) // 2 + nh),
             int((input_shape[1] - nw) // 2): int((input_shape[1] - nw) // 2 + nw)
             ]  
        pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_LINEAR)  # 恢复原图尺寸
        pr_mask = pr.argmax(axis=-1).astype(np.uint8)  # 生成最终掩码
        end_time = datetime.now()  
        # =========================================

        # 计算纯推理耗时
        infer_time_ms = (end_time - start_time).total_seconds() * 1000
        infer_time_ms = round(infer_time_ms, 2)

    # 生成可视化图像
    seg_img = np.zeros((original_h, original_w, 3), dtype=np.uint8)
    for class_idx in range(num_classes):
        seg_img[pr_mask == class_idx] = class_colors[class_idx]
    seg_img_pil = Image.fromarray(seg_img)
    result_vis = Image.blend(old_img, seg_img_pil, alpha=0.7)

    # 生成P模式原始掩码
    palette = []
    for color in class_colors:
        palette.extend(color)
    palette += [0] * (256 * 3 - len(palette))  # 补全调色板至256色（P模式要求）
    result_mask = Image.fromarray(pr_mask, mode="P")
    result_mask.putpalette(palette)

    return result_vis, result_mask, infer_time_ms  


# -------------------------- 6. 批量推理主函数 --------------------------
def batch_inference(config_path: str = "SemanticSeg_config.yaml"):
    # 步骤1：读取配置
    print("=" * 50)
    print("1. 读取配置文件...")
    config = read_config(config_path)
    dataset_config = config["dataset"]
    model_config = config["model"]
    train_config = config["train"]

    # 推理开关控制
    inference_flags = {
        "train": config["train_inference"] == 1,
        "val": config["val_inference"] == 1,
        "test": config["test_inference"] == 1
    }
    print(f"推理控制参数：{inference_flags}（1=推理，0=不推理）")

    # 筛选需要推理的数据集目录
    all_img_dirs = {
        "train": dataset_config["train_images"],
        "val": dataset_config["val_images"],
        "test": dataset_config["test_images"]
    }
    img_dirs = {
        data_type: img_dir
        for data_type, img_dir in all_img_dirs.items()
        if inference_flags[data_type]
    }
    if not img_dirs:
        print("警告：所有数据集的推理开关均为0，无需执行推理，程序退出。")
        return

    # 提取核心配置参数
    num_classes = model_config["num_classes"]
    input_shape = model_config["input_shape"]
    use_cuda = train_config["Cuda"]
    save_root_dir = train_config["save_dir"]

    # 步骤2：找到最新实验文件夹
    print("\n2. 查找最新实验文件夹...")
    latest_exp_dir = get_latest_exp_dir(save_root_dir)

    # 步骤3：创建结果目录并清空旧内容
    vis_root_dir = os.path.join(latest_exp_dir, "inference_visual_jpg")
    mask_root_dir = os.path.join(latest_exp_dir, "inference_results_png")
    time_json_root_dir = os.path.join(latest_exp_dir, "inference_time_json")  

    # 清空并创建可视化目录
    os.makedirs(vis_root_dir, exist_ok=True)
    for item in os.listdir(vis_root_dir):
        item_path = os.path.join(vis_root_dir, item)
        os.remove(item_path) if os.path.isfile(item_path) else shutil.rmtree(item_path)
    print(f"  已清空可视化结果目录（JPG）：{vis_root_dir}")

    # 清空并创建掩码目录
    os.makedirs(mask_root_dir, exist_ok=True)
    for item in os.listdir(mask_root_dir):
        item_path = os.path.join(mask_root_dir, item)
        os.remove(item_path) if os.path.isfile(item_path) else shutil.rmtree(item_path)
    print(f"  已清空P模式掩码目录（PNG）：{mask_root_dir}")

    # 清空并创建推理耗时JSON目录
    os.makedirs(time_json_root_dir, exist_ok=True)
    for item in os.listdir(time_json_root_dir):
        item_path = os.path.join(time_json_root_dir, item)
        os.remove(item_path) if os.path.isfile(item_path) else shutil.rmtree(item_path)
    print(f"  已清空推理耗时JSON目录：{time_json_root_dir}")

    # 创建数据集子目录
    vis_dirs, mask_dirs, time_json_dirs = {}, {}, {}
    for data_type in img_dirs.keys():
        vis_dir = os.path.join(vis_root_dir, data_type)
        mask_dir = os.path.join(mask_root_dir, data_type)
        time_json_dir = os.path.join(time_json_root_dir, data_type)
        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)
        os.makedirs(time_json_dir, exist_ok=True)
        vis_dirs[data_type] = vis_dir
        mask_dirs[data_type] = mask_dir
        time_json_dirs[data_type] = time_json_dir
        print(f"  已创建{data_type}可视化目录（JPG）：{vis_dir}")
        print(f"  已创建{data_type}P模式掩码目录（PNG）：{mask_dir}")
        print(f"  已创建{data_type}推理耗时JSON目录：{time_json_dir}")

    # 步骤4：加载模型和类别颜色
    print("\n4. 加载模型和类别颜色...")
    net = load_latest_model(latest_exp_dir, model_config, use_cuda)
    class_colors = [tuple(color) for color in model_config["classes_color"]]
    print(f"  类别数：{num_classes}，颜色映射：{class_colors}")

    # 步骤5：批量推理
    print("\n5. 开始批量推理...")
    supported_extensions = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")

    for data_type, img_dir in img_dirs.items():
        print(f"\n--- 推理{data_type}数据集 ---")
        if not os.path.exists(img_dir):
            print(f"  警告：{data_type}图片目录不存在：{img_dir}，跳过该数据集")
            continue

        # 筛选支持的图片文件
        img_files = [
            f for f in os.listdir(img_dir)
            if f.lower().endswith(supported_extensions) and os.path.isfile(os.path.join(img_dir, f))
        ]
        if not img_files:
            print(f"  警告：{data_type}图片目录下无支持格式的图片，跳过该数据集")
            continue

        # 进度条批量处理
        pbar = tqdm(img_files, desc=f"处理{data_type}图片")
        for img_name in pbar:
            base_name = os.path.splitext(img_name)[0]
            vis_save_path = os.path.join(vis_dirs[data_type], f"{base_name}.jpg")
            mask_save_path = os.path.join(mask_dirs[data_type], f"{base_name}.png")
            time_json_save_path = os.path.join(time_json_dirs[data_type], f"{base_name}.json")

            try:
                # 调用推理函数
                result_vis, result_mask, infer_time_ms = infer_single_image(
                    image_path=os.path.join(img_dir, img_name),
                    net=net,
                    input_shape=input_shape,
                    num_classes=num_classes,
                    class_colors=class_colors,
                    use_cuda=use_cuda
                )

                # 存图操作
                result_vis.save(vis_save_path, "JPEG", quality=95)
                result_mask.save(mask_save_path, "PNG")

                # 保存推理耗时JSON
                time_data = {"inference_time_ms": infer_time_ms}
                with open(time_json_save_path, 'w', encoding='utf-8') as f:
                    json.dump(time_data, f, ensure_ascii=False, indent=2)

                pbar.set_postfix({"状态": f"已保存：{base_name}.jpg + .png + .json | 推理耗时：{infer_time_ms}ms"})
            except Exception as e:
                pbar.set_postfix({"状态": f"失败：{str(e)[:20]}..."})
                continue

    print("\n" + "=" * 50)
    print(f"批量推理完成！")
    print(f"可视化结果（JPG）保存至：{vis_root_dir}")
    print(f"P模式掩码（PNG）保存至：{mask_root_dir}")
    print(f"推理耗时（JSON）保存至：{time_json_root_dir}")
    print("=" * 50)


# -------------------------- 7. 程序入口 --------------------------
if __name__ == "__main__":
    CONFIG_FILE_PATH = "SemanticSeg_config.yaml"
    try:
        batch_inference(config_path=CONFIG_FILE_PATH)
    except Exception as e:
        print(f"\n批量推理失败：{str(e)}")
        raise