import os
import sys
import cv2
import yaml
import torch
import numpy as np
import onnxruntime as ort
from PIL import Image
import matplotlib.pyplot as plt
from nets.deeplabv3_plus import DeepLab
from utils.utils import cvtColor, preprocess_input, resize_image

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class ONNXValidator:
    def __init__(self, config_path, onnx_path, test_image_path):
        """初始化验证器"""
        self.config = self._read_config(config_path)
        self.onnx_path = onnx_path
        self.test_image_path = test_image_path
        self.num_classes = self.config["model"]["num_classes"]
        self.input_shape = tuple(self.config["model"]["input_shape"])  # (H, W)
        self.device = torch.device("cpu")  # 统一使用CPU验证，避免环境差异

        # 加载模型
        self.pytorch_model = self._load_pytorch_model()
        self.ort_sess, self.input_name, self.output_name = self._load_onnx_model()

        # 初始化类别颜色映射
        self.class_colors = self._get_class_colors()

    def _read_config(self, config_path):
        """读取配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在：{config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config

    def _load_pytorch_model(self):
        """加载PyTorch模型（作为基准）"""
        # 获取最新权重路径
        output_root = self.config["train"]["save_dir"]
        exp_dirs = [d for d in os.listdir(output_root) if
                    d.startswith("exp_") and os.path.isdir(os.path.join(output_root, d))]
        exp_dirs.sort(reverse=True)
        latest_exp = os.path.join(output_root, exp_dirs[0])
        weights_path = os.path.join(latest_exp, "weights", "best_epoch_weights.pth")

        # 加载模型
        model = DeepLab(
            num_classes=self.num_classes,
            backbone=self.config["model"]["backbone"],
            downsample_factor=self.config["model"]["downsample_factor"],
            pretrained=False
        )
        pretrained_dict = torch.load(weights_path, map_location=self.device)
        model_dict = model.state_dict()
        new_pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items() if
                               k.replace("module.", "") in model_dict}
        model_dict.update(new_pretrained_dict)
        model.load_state_dict(model_dict)
        model.eval()
        model.to(self.device)
        print(f"PyTorch模型加载完成，匹配参数：{len(new_pretrained_dict)}/{len(model_dict)}")
        return model

    def _load_onnx_model(self):
        """加载ONNX模型"""
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(f"ONNX模型不存在：{self.onnx_path}")

        ort_sess = ort.InferenceSession(
            self.onnx_path,
            providers=["CPUExecutionProvider"]
        )
        input_name = ort_sess.get_inputs()[0].name
        output_name = ort_sess.get_outputs()[0].name

        # 打印ONNX模型信息
        input_shape = ort_sess.get_inputs()[0].shape
        output_shape = ort_sess.get_outputs()[0].shape
        print(f"\nONNX模型信息：")
        print(f"  输入名称：{input_name}，形状：{input_shape}")
        print(f"  输出名称：{output_name}，形状：{output_shape}")
        return ort_sess, input_name, output_name

    def _get_class_colors(self):
        """获取类别颜色映射"""
        if self.num_classes <= 21:
            # 预设颜色（前10类）
            colors = [
                (0, 0, 0),  # 0: 背景
                (255, 0, 0),  # 1: 类别1
                (0, 255, 0),  # 2: 类别2
                (0, 0, 255),  # 3: 类别3
                (255, 255, 0),  # 4: 类别4
                (255, 0, 255),  # 5: 类别5
                (0, 255, 255),  # 6: 类别6
                (128, 0, 0),  # 7: 类别7
                (0, 128, 0),  # 8: 类别8
                (0, 0, 128)  # 9: 类别9
            ]
            return colors[:self.num_classes]
        else:
            # 自动生成颜色
            import colorsys
            hsv_tuples = [(x / self.num_classes, 0.8, 0.8) for x in range(self.num_classes)]
            return [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*hsv)) for hsv in hsv_tuples]

    def preprocess(self, image_path):
        """预处理图像（与训练/导出保持一致）"""
        # 读取图像
        image = Image.open(image_path).convert('RGB')
        original_img = image.copy()
        original_w, original_h = original_img.size

        # 调整尺寸（保持比例+填充）
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))  # (W, H)
        image_data = np.array(image_data, dtype=np.float32)

        # 预处理（归一化等）
        image_data = preprocess_input(image_data)

        # 转换格式：[H, W, C] → [C, H, W] → [1, C, H, W]
        image_data = np.transpose(image_data, (2, 0, 1))
        image_data = np.expand_dims(image_data, axis=0)

        print(f"\n图像预处理完成：")
        print(f"  原始尺寸：{original_w}×{original_h}（宽×高）")
        print(f"  缩放后有效尺寸：{nw}×{nh}（宽×高）")
        print(f"  模型输入尺寸：{image_data.shape}（N×C×H×W）")
        return image_data, original_img, original_w, original_h, nw, nh

    def postprocess(self, output, original_w, original_h, nw, nh):
        """后处理输出（裁剪填充区域+调整回原始尺寸）"""
        # 输出形状应为[H, W, C]
        if output.ndim != 3:
            raise ValueError(f"后处理输入维度错误：需3维[H,W,C]，实际{output.ndim}维")

        h, w, c = output.shape
        print(f"后处理输入形状：{h}×{w}×{c}（H×W×C）")

        # 计算裁剪范围（去除填充区域）
        h_start = int((h - nh) // 2)
        h_end = h_start + nh
        w_start = int((w - nw) // 2)
        w_end = w_start + nw

        # 验证裁剪范围
        if h_start < 0 or h_end > h or w_start < 0 or w_end > w:
            raise ValueError(f"裁剪范围无效：H={h}, W={w}, nw={nw}, nh={nh}")

        # 裁剪
        output_cropped = output[h_start:h_end, w_start:w_end, :]
        print(f"裁剪后形状：{output_cropped.shape}（H×W×C）")

        # 验证裁剪后非空
        if output_cropped.size == 0:
            raise RuntimeError("裁剪后数组为空，无法进行resize")

        # 调整回原始尺寸
        output_resized = cv2.resize(
            output_cropped,
            (original_w, original_h),
            interpolation=cv2.INTER_LINEAR
        )
        print(f"最终输出形状：{output_resized.shape}（H×W×C）")
        return output_resized

    def predict_pytorch(self, image_data):
        """PyTorch模型推理"""
        with torch.no_grad():
            tensor_img = torch.from_numpy(image_data).to(self.device)
            output = self.pytorch_model(tensor_img)[0]  # [C, H, W]
            # 转为概率图 [H, W, C]
            output_prob = torch.nn.functional.softmax(output.permute(1, 2, 0), dim=-1).cpu().numpy()
        print(f"PyTorch推理输出形状：{output_prob.shape}（H×W×C）")
        return output_prob

    def predict_onnx(self, image_data):
        """ONNX模型推理"""
        output = self.ort_sess.run([self.output_name], {self.input_name: image_data})[0]  # [1, C, H, W]
        # 转为概率图 [H, W, C]
        output_prob = np.transpose(output[0], (1, 2, 0))
        print(f"ONNX推理输出形状：{output_prob.shape}（H×W×C）")
        return output_prob

    def validate(self):
        """执行完整验证流程"""
        # 1. 预处理
        image_data, original_img, original_w, original_h, nw, nh = self.preprocess(self.test_image_path)

        # 2. 推理
        pytorch_prob = self.predict_pytorch(image_data)
        onnx_prob = self.predict_onnx(image_data)

        # 3. 后处理
        pytorch_prob_post = self.postprocess(pytorch_prob, original_w, original_h, nw, nh)
        onnx_prob_post = self.postprocess(onnx_prob, original_w, original_h, nw, nh)

        # 4. 生成掩码（取概率最大的类别）
        pytorch_mask = np.argmax(pytorch_prob_post, axis=-1)
        onnx_mask = np.argmax(onnx_prob_post, axis=-1)

        # 5. 数值对比
        self._compare_results(pytorch_prob_post, onnx_prob_post, pytorch_mask, onnx_mask)

        # 6. 可视化
        self._visualize(original_img, pytorch_mask, onnx_mask)

    def _compare_results(self, pytorch_prob, onnx_prob, pytorch_mask, onnx_mask):
        """对比PyTorch和ONNX的输出结果"""
        # 概率图最大差异
        prob_diff = np.abs(pytorch_prob - onnx_prob).max()
        # 掩码一致率
        mask_acc = np.mean(pytorch_mask == onnx_mask) * 100

        print(f"\n===== 结果对比 =====")
        print(f"概率图最大差异：{prob_diff:.6f}（建议<1e-4）")
        print(f"类别掩码一致率：{mask_acc:.2f}%（建议>99.9%）")

        # 验证结论
        if prob_diff < 1e-4 and mask_acc > 99.9:
            print("✅ ONNX模型验证通过！与PyTorch输出一致")
        elif prob_diff < 5e-3 and mask_acc > 99.0:
            print("⚠️ ONNX模型基本通过！差异在可接受范围")
        else:
            print("❌ ONNX模型验证失败！差异过大")

    def _visualize(self, original_img, pytorch_mask, onnx_mask):
        """可视化对比结果"""
        plt.figure(figsize=(18, 6))
        original_w, original_h = original_img.size

        # 1. 原始图像
        plt.subplot(131)
        plt.imshow(original_img)
        plt.title("原始图像")
        plt.axis("off")
        plt.text(10, original_h - 20, f"尺寸：{original_w}×{original_h}",
                 color="white", bbox=dict(facecolor="black", alpha=0.5))

        # 2. PyTorch结果
        plt.subplot(132)
        pytorch_vis = np.zeros((original_h, original_w, 3), dtype=np.uint8)
        for cls_id, color in enumerate(self.class_colors):
            pytorch_vis[pytorch_mask == cls_id] = color
        plt.imshow(pytorch_vis)
        plt.title("PyTorch 分割结果")
        plt.axis("off")

        # 3. ONNX结果
        plt.subplot(133)
        onnx_vis = np.zeros((original_h, original_w, 3), dtype=np.uint8)
        for cls_id, color in enumerate(self.class_colors):
            onnx_vis[onnx_mask == cls_id] = color
        plt.imshow(onnx_vis)
        plt.title("ONNX 分割结果")
        plt.axis("off")

        # 保存并显示
        plt.tight_layout()
        save_path = "onnx_vs_pytorch.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\n对比图已保存至：{os.path.abspath(save_path)}")
        plt.show(block=True)
        plt.show()


if __name__ == "__main__":
    # 配置路径（根据实际情况修改）
    config_path = "E:/WT/AI_Train_SemanticSeg/SemanticSeg/SemanticSeg_config.yaml"
    onnx_path = "E:/WT/AI_Train_SemanticSeg/SemanticSeg_Project/weights/114_SemanticSeg.onnx"
    test_image_path = "E:/WT/AI_Train_SemanticSeg/SemanticSeg_Project/datasets/images/test/1_2_09_49_40_341.jpg"

    try:
        validator = ONNXValidator(config_path, onnx_path, test_image_path)
        validator.validate()
    except Exception as e:
        print(f"验证失败：{str(e)}")
        sys.exit(1)
