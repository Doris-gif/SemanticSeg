import os
import sys
import yaml
import torch
import numpy as np
import onnx
import onnxsim
from typing import Tuple
from nets.deeplabv3_plus import DeepLab  # 导入训练时使用的Deeplab模型类


# -------------------------- 1. 添加softmax包装类（确保输出概率与PyTorch一致） --------------------------
class DeepLabWithSoftmax(torch.nn.Module):
    """包装原始模型，添加softmax输出层"""

    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model

    def forward(self, x):
        # 原始模型输出logits：[N, C, H, W]
        logits = self.original_model(x)
        # 应用softmax转为概率：[N, C, H, W] → [N, H, W, C] → softmax → [N, C, H, W]
        prob = torch.nn.functional.softmax(logits.permute(0, 2, 3, 1), dim=-1)
        return prob.permute(0, 3, 1, 2)  # 转回[N, C, H, W]格式


def get_latest_exp_dir(output_root: str) -> str:
    """从输出根目录中找到最新的实验文件夹"""
    if not os.path.exists(output_root):
        raise FileNotFoundError(f"实验根目录不存在：{output_root}")

    exp_dirs = [
        d for d in os.listdir(output_root)
        if os.path.isdir(os.path.join(output_root, d)) and d.startswith("exp_")
    ]

    if not exp_dirs:
        raise FileNotFoundError(f"实验根目录下无实验文件夹（需以'exp_'开头）：{output_root}")

    exp_dirs.sort(reverse=True)
    latest_exp_dir = os.path.join(output_root, exp_dirs[0])
    print(f"找到最新实验文件夹：{latest_exp_dir}")
    return latest_exp_dir


def get_best_weights_path(exp_dir: str) -> str:
    """从最新实验文件夹中获取最佳权重文件路径"""
    weights_dir = os.path.join(exp_dir, "weights")
    if not os.path.exists(weights_dir):
        raise FileNotFoundError(f"权重目录不存在：{weights_dir}")

    best_weights_name = "best_epoch_weights.pth"
    best_weights_path = os.path.join(weights_dir, best_weights_name)

    if not os.path.exists(best_weights_path):
        raise FileNotFoundError(
            f"最新实验文件夹的权重目录中无{best_weights_name}，请检查训练是否正常完成"
        )
    print(f"找到最佳权重文件：{best_weights_path}")
    return best_weights_path


def load_deeplab_model(config: dict, weights_path: str) -> torch.nn.Module:
    """加载DeeplabV3+模型并加载最佳权重"""
    model_cfg = config["model"]
    num_classes = model_cfg["num_classes"]
    backbone = model_cfg["backbone"]
    downsample_factor = model_cfg["downsample_factor"]
    input_shape = model_cfg["input_shape"]  # (H, W)

    print(f"\n模型参数：")
    print(f"  输入形状：{input_shape} (H×W)")
    print(f"  类别数（含背景）：{num_classes}")
    print(f"  主干网络：{backbone}")
    print(f"  下采样因子：{downsample_factor}")

    model = DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=False
    )

    # CPU模式加载（避免部署环境无GPU）
    device = torch.device("cpu")
    pretrained_dict = torch.load(weights_path, map_location=device)

    # 处理分布式训练权重前缀
    model_dict = model.state_dict()
    new_pretrained_dict = {}
    for k, v in pretrained_dict.items():
        key = k.replace("module.", "") if k.startswith("module.") else k
        if key in model_dict and model_dict[key].shape == v.shape:
            new_pretrained_dict[key] = v

    model_dict.update(new_pretrained_dict)
    model.load_state_dict(model_dict)
    print(f"成功加载权重，匹配参数键数：{len(new_pretrained_dict)}")

    # 设为eval模式（确保导出时算子为推理态）
    model.eval()
    model.to(device)
    print(f"模型已切换至eval模式")
    return model


def export_onnx(
        model: torch.nn.Module,
        input_shape: Tuple[int, int],  # (H, W)
        onnx_save_path: str,
        onnx_name: str,
        opset_version: int = 12,
        dynamic_batch: bool = True,
        simplify: bool = True
) -> None:
    """导出ONNX模型（修复类型转换错误）"""
    # 创建保存目录
    os.makedirs(onnx_save_path, exist_ok=True)
    onnx_full_path = os.path.join(onnx_save_path, f"{onnx_name}.onnx")

    print(f"\n开始导出ONNX：")
    print(f"  ONNX版本：{onnx.__version__}")
    print(f"  保存路径：{onnx_full_path}")
    print(f"  算子集版本：{opset_version}")
    print(f"  支持动态Batch：{dynamic_batch}")
    print(f"  启用ONNX简化：{simplify}")

    # 使用带softmax的包装模型
    model_with_softmax = DeepLabWithSoftmax(model)

    # -------------------------- 2. 虚拟输入处理（核心修复：解决类型转换错误） --------------------------
    batch_size = 1
    channels = 3
    H, W = input_shape
    device = next(model.parameters()).device

    # 导入预处理函数（与训练一致）
    try:
        from utils.utils import preprocess_input
    except ImportError:
        # 自动添加项目根目录到Python路径（解决导入问题）
        project_root = os.path.dirname(os.path.abspath(__file__))
        if project_root not in sys.path:
            sys.path.append(project_root)
        from utils.utils import preprocess_input

    # 生成模拟图像并预处理（修复类型错误的关键步骤）
    dummy_img_np = np.random.randint(0, 256, (batch_size, H, W, channels), dtype=np.uint8)  # 模拟0~255图像
    dummy_img_np = dummy_img_np.astype(np.float32)  # 核心修复：先转为float32，避免后续除法类型错误
    dummy_img_preprocessed = preprocess_input(dummy_img_np)  # 此时可正常执行浮点运算
    dummy_input = torch.from_numpy(dummy_img_preprocessed.transpose(0, 3, 1, 2)).to(device, dtype=torch.float32)

    print(f"  虚拟输入形状：{dummy_input.shape} (N×C×H×W)")
    print(f"  虚拟输入值范围：[{dummy_input.min():.2f}, {dummy_input.max():.2f}]（已应用预处理）")

    # 配置动态维度
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "images": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
        print(f"  动态维度：batch_size（范围：1~任意）")

    # 导出ONNX
    with torch.no_grad():  # 关闭梯度，减小文件体积
        torch.onnx.export(
            model=model_with_softmax,  # 导出带softmax的模型
            args=dummy_input,
            f=onnx_full_path,
            opset_version=opset_version,
            do_constant_folding=True,  # 折叠常量运算
            input_names=["images"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            verbose=False,
            training=torch.onnx.TrainingMode.EVAL
        )

    # 验证ONNX模型合法性
    print(f"\n验证ONNX模型合法性...")
    try:
        model_onnx = onnx.load(onnx_full_path)
        onnx.checker.check_model(model_onnx)
        print(f"ONNX模型检查通过")
    except Exception as e:
        raise RuntimeError(f"ONNX模型检查失败：{str(e)}") from e

    # 简化ONNX模型
    if simplify:
        print(f"\n开始简化ONNX模型（onnx-simplifier {onnxsim.__version__}）...")
        try:
            model_onnx, check = onnxsim.simplify(
                model_onnx,
                dynamic_input_shape=dynamic_batch,
                input_shapes={"images": (1, 3, input_shape[0], input_shape[1])}
            )
            assert check, "ONNX简化断言失败（模型结构异常）"
            onnx.save(model_onnx, onnx_full_path)
            print(f"ONNX模型简化成功")
        except Exception as e:
            raise RuntimeError(f"ONNX简化失败：{str(e)}") from e

    # 最终验证文件有效性
    if os.path.exists(onnx_full_path) and os.path.getsize(onnx_full_path) > 0:
        file_size = os.path.getsize(onnx_full_path) / 1024 / 1024
        print(f"\n✅ ONNX导出完成！")
        print(f"   文件路径：{onnx_full_path}")
        print(f"   文件大小：{file_size:.2f} MB")
    else:
        raise RuntimeError("ONNX导出失败：生成的文件为空或不存在")


def read_config(config_path: str) -> dict:
    """读取配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        required_sections = ["train", "model"]
        for sec in required_sections:
            if sec not in config:
                raise KeyError(f"配置文件缺少必要章节：{sec}")

        # 验证模型参数
        model_cfg = config["model"]
        required_model_keys = ["input_shape", "num_classes", "backbone", "downsample_factor"]
        for key in required_model_keys:
            if key not in model_cfg:
                raise KeyError(f"model章节缺少参数：{key}")
        model_cfg["input_shape"] = [int(x) for x in model_cfg["input_shape"]]

        # 验证训练参数
        train_cfg = config["train"]
        train_cfg.setdefault("onnx_simplify", True)
        required_train_keys = ["save_dir", "onnx_save_path", "onnx_name", "onnx_simplify"]
        for key in required_train_keys:
            if key not in train_cfg:
                raise KeyError(f"train章节缺少参数：{key}")

        return config

    except yaml.YAMLError as e:
        raise ValueError(f"配置文件格式错误（YAML）：{str(e)}")


def main(config_path: str = "./SemanticSeg_config.yaml"):
    """主函数"""
    try:
        # 1. 读取配置
        print("=" * 50)
        print("1. 读取配置文件...")
        config = read_config(config_path)
        print(f"配置文件读取成功：{config_path}")

        # 提取配置参数
        output_root = config["train"]["save_dir"]
        onnx_save_path = config["train"]["onnx_save_path"]
        onnx_name = config["train"]["onnx_name"]
        onnx_simplify = config["train"]["onnx_simplify"]

        # 2. 查找最新权重
        print("\n" + "=" * 50)
        print("2. 查找最新实验权重...")
        latest_exp_dir = get_latest_exp_dir(output_root)
        best_weights_path = get_best_weights_path(latest_exp_dir)

        # 3. 加载模型
        print("\n" + "=" * 50)
        print("3. 加载模型和权重...")
        model = load_deeplab_model(config, best_weights_path)
        input_shape = config["model"]["input_shape"]

        # 4. 导出ONNX
        print("\n" + "=" * 50)
        print("4. 导出ONNX模型...")
        export_onnx(
            model=model,
            input_shape=input_shape,
            onnx_save_path=onnx_save_path,
            onnx_name=onnx_name,
            opset_version=12,
            dynamic_batch=True,
            simplify=onnx_simplify
        )

        print("\n" + "=" * 50)
        print("🎉 所有流程完成！ONNX模型可用于后续部署（如TensorRT、OpenVINO）。")

    except Exception as e:
        print(f"\n 导出过程出错：{str(e)}")
        raise


if __name__ == "__main__":
    main(config_path="./SemanticSeg_config.yaml")
