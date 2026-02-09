import os
import matplotlib
import torch
import torch.nn.functional as F
import cv2
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from matplotlib import pyplot as plt
import scipy.signal

from .utils import cvtColor, preprocess_input, resize_image
from .utils_metrics import compute_mIoU


class LossHistory():
    def __init__(self, log_dir, model, input_shape):
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []

        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        try:
            dummy_input = torch.randn(2, 3, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy_input)
        except:
            pass

    def append_loss(self, epoch, loss, val_loss):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        self.val_loss.append(val_loss)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss) + "\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(str(val_loss) + "\n")

        self.writer.add_scalar('loss', loss, epoch)
        self.writer.add_scalar('val_loss', val_loss, epoch)
        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth=2, label='train loss')
        plt.plot(iters, self.val_loss, 'coral', linewidth=2, label='val loss')
        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15
            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle='--', linewidth=2,
                     label='smooth train loss')
            plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle='--', linewidth=2,
                     label='smooth val loss')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")
        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))
        plt.cla()
        plt.close("all")


class EvalCallback():
    def __init__(self, net, input_shape, num_classes, image_ids, val_image_dir, val_label_dir,
                 log_dir, cuda, miou_out_path=".temp_miou_out", eval_flag=True, period=1):
        super(EvalCallback, self).__init__()

        self.net = net
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.image_ids = image_ids  # 验证集样本ID列表（原始标注行）
        self.val_image_dir = val_image_dir  # 验证集图像文件夹路径
        self.val_label_dir = val_label_dir  # 验证集标签文件夹路径
        self.log_dir = log_dir
        self.cuda = cuda
        self.miou_out_path = miou_out_path  # 临时保存预测结果的路径
        self.eval_flag = eval_flag
        self.period = period  # 评估周期

        # 核心修复：保留整行内容作为样本ID（不按空格分割）
        self.image_ids = [image_id.strip() for image_id in image_ids]  # 仅去除首尾空白，不分割
        self.mious = [0]  # 记录mIoU历史
        self.epoches = [0]  # 记录epoch历史
        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write("0.0\n")

    def get_miou_png(self, image):
        """生成预测的分割掩码（用于计算mIoU）"""
        image = cvtColor(image)  # 转为RGB
        orininal_h = np.array(image).shape[0]
        orininal_w = np.array(image).shape[1]
        # 调整图像尺寸（保持比例，添加灰条）
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        # 预处理（添加batch维度+通道转置）
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()
            # 模型预测
            pr = self.net(images)[0]  # 取第一个样本的预测结果
            # 转置为(H,W,C)并计算softmax（获取概率）
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            # 裁剪掉灰条部分
            pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]
            # 缩放回原始尺寸
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR)
            # 取每个像素的最大概率类别
            pr = pr.argmax(axis=-1)

        return Image.fromarray(np.uint8(pr))  # 转为PIL图像

    def on_epoch_end(self, epoch, model_eval):
        """每个epoch结束时执行评估（计算mIoU）"""
        if epoch % self.period == 0 and self.eval_flag:
            self.net = model_eval  # 更新当前模型
            # 清空临时文件夹
            if os.path.exists(self.miou_out_path):
                shutil.rmtree(self.miou_out_path)
            os.makedirs(self.miou_out_path, exist_ok=True)
            pred_dir = os.path.join(self.miou_out_path, 'detection-results')
            os.makedirs(pred_dir, exist_ok=True)

            print("开始计算mIoU...")
            # 生成所有验证集样本的预测掩码
            for image_id in tqdm(self.image_ids):
                # 读取原始图像（支持多种格式）
                image_path = None
                for ext in ['.jpg', '.png', '.jpeg', '.bmp']:
                    temp_path = os.path.join(self.val_image_dir, f"{image_id}{ext}")
                    if os.path.exists(temp_path):
                        image_path = temp_path
                        break
                if image_path is None:
                    raise FileNotFoundError(f"未找到验证集图像：{image_id}（路径：{self.val_image_dir}）")

                image = Image.open(image_path)
                # 生成预测掩码并保存
                pred_mask = self.get_miou_png(image)
                pred_mask.save(os.path.join(pred_dir, f"{image_id}.png"))

            # 计算mIoU（gt_dir为真实标签路径，pred_dir为预测结果路径）
            print("=========================================开始计算mIoU指标============================================")
            _, IoUs, _, _ = compute_mIoU(
                gt_dir=self.val_label_dir,  # 真实标签文件夹
                pred_dir=pred_dir,  # 预测结果文件夹
                png_name_list=self.image_ids,  # 样本ID列表（完整名称）
                num_classes=self.num_classes,
                name_classes=None  # 可选：类别名称列表
            )
            temp_miou = np.nanmean(IoUs) * 100  # 平均mIoU（转为百分比）

            # 记录mIoU历史
            self.mious.append(temp_miou)
            self.epoches.append(epoch)

            # 保存mIoU到文件
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(f"{temp_miou:.2f}\n")

            # 绘制mIoU曲线
            plt.figure()
            plt.plot(self.epoches, self.mious, 'red', linewidth=2, label='val mIoU')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('mIoU (%)')
            plt.title('mIoU Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_miou.png"))
            plt.cla()
            plt.close("all")

            print(f"当前epoch {epoch} 的mIoU：{temp_miou:.2f}%")
            # 删除临时文件夹
            shutil.rmtree(self.miou_out_path, ignore_errors=True)