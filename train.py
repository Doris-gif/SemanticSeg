import datetime
import os
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from typing import Dict

from nets.deeplabv3_plus import DeepLab
from nets.deeplabv3_training import (get_lr_scheduler, set_optimizer_lr,
                                     weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import (download_weights, seed_everything, show_config,
                         worker_init_fn)
from utils.utils_fit import fit_one_epoch


# -------------------------- 1. 配置解析（全动态，适配任意类别） --------------------------
def str_to_num(value, key):
    if isinstance(value, (int, float)):
        return value
    elif isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                raise ValueError(f"{key} 的值 '{value}' 无法转为数字，请检查配置文件")
    else:
        raise ValueError(f"{key} 的类型 {type(value)} 不支持")


def read_config(config_path: str) -> Dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        required_sections = ["dataset", "model", "train", "train_stage", "optimizer", "loss"]
        for section in required_sections:
            if section not in config:
                raise KeyError(f"配置文件缺少必要章节：{section}")

        # 模型参数校验（动态适配类别数/颜色）
        model_cfg = config["model"]
        model_cfg["input_shape"] = [str_to_num(x, "model.input_shape") for x in model_cfg["input_shape"]]
        model_cfg["num_classes"] = str_to_num(model_cfg["num_classes"], "model.num_classes")
        model_cfg["downsample_factor"] = str_to_num(model_cfg["downsample_factor"], "model.downsample_factor")
        if not isinstance(model_cfg["pretrained"], bool):
            raise ValueError("model.pretrained 必须是 True/False（无引号）")
        
        # 核心：校验类别颜色配置（动态适配任意任务）
        if "classes_color" not in model_cfg:
            raise KeyError("model章节必须配置classes_color（每个类别对应RGB颜色列表）")
        if not isinstance(model_cfg["classes_color"], list) or len(model_cfg["classes_color"]) != model_cfg["num_classes"]:
            raise ValueError(f"model.classes_color必须是长度为{model_cfg['num_classes']}的列表（每个类别对应一个RGB颜色）")
        for idx, rgb in enumerate(model_cfg["classes_color"]):
            if not isinstance(rgb, list) or len(rgb) != 3:
                raise ValueError(f"model.classes_color[{idx}]必须是3个数字的RGB列表（如[0,0,0]）")
            model_cfg["classes_color"][idx] = [str_to_num(c, f"model.classes_color[{idx}]") for c in rgb]

        # 训练阶段参数校验
        train_stage_cfg = config["train_stage"]
        for key in ["Init_Epoch", "Freeze_Epoch", "UnFreeze_Epoch", "Freeze_batch_size", "Unfreeze_batch_size"]:
            train_stage_cfg[key] = str_to_num(train_stage_cfg[key], f"train_stage.{key}")

        # 优化器参数校验
        optimizer_cfg = config["optimizer"]
        for key in ["Init_lr", "Min_lr", "momentum", "weight_decay"]:
            optimizer_cfg[key] = str_to_num(optimizer_cfg[key], f"optimizer.{key}")

        # 训练基础参数校验
        train_cfg = config["train"]
        if not isinstance(train_cfg["Cuda"], bool):
            raise ValueError("train.Cuda 必须是 True/False")
        train_cfg["seed"] = str_to_num(train_cfg["seed"], "train.seed")
        train_cfg["num_workers"] = str_to_num(train_cfg["num_workers"], "train.num_workers")
        train_cfg["save_period"] = str_to_num(train_cfg["save_period"], "train.save_period")
        if not isinstance(train_cfg["eval_flag"], bool):
            raise ValueError("train.eval_flag 必须是 True/False")
        if train_cfg["eval_flag"]:
            train_cfg["eval_period"] = str_to_num(train_cfg["eval_period"], "train.eval_period")

        # 损失函数参数校验
        loss_cfg = config["loss"]
        if not isinstance(loss_cfg["dice_loss"], bool) or not isinstance(loss_cfg["focal_loss"], bool):
            raise ValueError("loss.dice_loss/focal_loss 必须是 True/False")

        return config
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件格式错误：{str(e)}")


if __name__ == "__main__":
    # -------------------------- 2. 读取配置 & 验证参数 --------------------------
    CONFIG_PATH = "./SemanticSeg_config.yaml"
    config = read_config(CONFIG_PATH)

    dataset_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    train_stage_cfg = config["train_stage"]
    optimizer_cfg = config["optimizer"]
    loss_cfg = config["loss"]

    # 提取参数（全动态，无硬编码）
    Cuda = train_cfg["Cuda"]
    seed = train_cfg["seed"]
    distributed = train_cfg["distributed"]
    sync_bn = train_cfg["sync_bn"]
    fp16 = train_cfg["fp16"]
    num_workers = train_cfg["num_workers"]

    backbone = model_cfg["backbone"]
    pretrained = model_cfg["pretrained"]
    model_path = model_cfg["model_path"]
    downsample_factor = model_cfg["downsample_factor"]
    num_classes = model_cfg["num_classes"]
    input_shape = model_cfg["input_shape"]
    classes_color = model_cfg["classes_color"]  # 动态读取类别颜色

    Init_Epoch = train_stage_cfg["Init_Epoch"]
    Freeze_Epoch = train_stage_cfg["Freeze_Epoch"]
    UnFreeze_Epoch = train_stage_cfg["UnFreeze_Epoch"]
    Freeze_batch_size = train_stage_cfg["Freeze_batch_size"]
    Unfreeze_batch_size = train_stage_cfg["Unfreeze_batch_size"]
    Freeze_Train = train_stage_cfg["Freeze_Train"]

    optimizer_type = optimizer_cfg["type"]
    Init_lr = float(optimizer_cfg["Init_lr"])
    Min_lr = float(optimizer_cfg["Min_lr"])
    momentum = float(optimizer_cfg["momentum"])
    weight_decay = float(optimizer_cfg["weight_decay"])
    lr_decay_type = optimizer_cfg["lr_decay_type"]

    save_period = train_cfg["save_period"]
    save_root = train_cfg["save_dir"]
    eval_flag = train_cfg["eval_flag"]
    eval_period = train_cfg["eval_period"]

    dice_loss = loss_cfg["dice_loss"]
    focal_loss = loss_cfg["focal_loss"]

    # 生成类别权重：动态适配类别数（背景权重1.0，其他2.0）
    cls_weights = np.full(num_classes, 2.0, dtype=np.float32)
    cls_weights[0] = 1.0  # 背景类别固定为索引0

    # -------------------------- 创建实验目录 --------------------------
    time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(save_root, f"exp_{time_str}")
    weights_dir = os.path.join(exp_dir, "weights")
    epochs_dir = os.path.join(exp_dir, "epochs")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(epochs_dir, exist_ok=True)
    print(f"\n实验目录已创建：{exp_dir}")
    print(f"权重路径：{weights_dir}")
    print(f"每轮损失路径：{epochs_dir}\n")

    # -------------------------- 4. 初始化设备/种子 --------------------------
    seed_everything(seed)
    ngpus_per_node = torch.cuda.device_count() if Cuda else 0

    if distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device('cuda' if (Cuda and torch.cuda.is_available()) else 'cpu')
        local_rank = 0
        rank = 0

    # -------------------------- 5. 加载权重 --------------------------
    if pretrained:
        if distributed:
            if local_rank == 0:
                download_weights(backbone)
            dist.barrier()
        else:
            download_weights(backbone)

    model = DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=pretrained
    )

    if not pretrained:
        weights_init(model)
        if local_rank == 0:
            print("使用随机初始化权重（pretrained=False）")

    if model_path != '' and os.path.exists(model_path):
        if local_rank == 0:
            print(f"加载预训练权重：{model_path}")
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)

        if local_rank == 0:
            print(f"成功加载权重键：{len(load_key)}个，未加载：{len(no_load_key)}个")

    # -------------------------- 6. 损失记录器 --------------------------
    if local_rank == 0:
        loss_history = LossHistory(exp_dir, model, input_shape=input_shape)
    else:
        loss_history = None

    # -------------------------- 7. 混合精度 --------------------------
    scaler = None
    if fp16 and Cuda and torch.cuda.is_available():
        from torch.cuda.amp import GradScaler as GradScaler
        scaler = GradScaler()
        if local_rank == 0:
            print("启用混合精度训练（fp16=True）")

    # -------------------------- 8. 模型并行 --------------------------
    model_train = model.train()

    if sync_bn and ngpus_per_node > 1 and distributed:
        model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)
    if Cuda:
        if distributed:
            model_train = model_train.cuda(local_rank)
            model_train = torch.nn.parallel.DistributedDataParallel(model_train, device_ids=[local_rank])
        else:
            model_train = torch.nn.DataParallel(model).cuda()
            cudnn.benchmark = True

    # -------------------------- 9. 加载数据集 --------------------------
    for key in ["train_annotations", "val_annotations"]:
        if not os.path.exists(dataset_cfg[key]):
            raise FileNotFoundError(f"标注文件不存在：{dataset_cfg[key]}")

    with open(dataset_cfg["train_annotations"], "r", encoding='utf-8') as f:
        train_lines = f.readlines()
    with open(dataset_cfg["val_annotations"], "r", encoding='utf-8') as f:
        val_lines = f.readlines()

    num_train = len(train_lines)
    num_val = len(val_lines)
    if local_rank == 0:
        print(f"训练样本数：{num_train}，验证样本数：{num_val}")

    # -------------------------- 10. 显示配置 --------------------------
    if local_rank == 0:
        show_config(
            num_classes=num_classes, backbone=backbone, model_path=model_path, input_shape=input_shape,
            Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch,
            Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size, Freeze_Train=Freeze_Train,
            Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum,
            lr_decay_type=lr_decay_type, save_period=save_period, save_dir=exp_dir,
            num_workers=num_workers, num_train=num_train, num_val=num_val
        )

    # -------------------------- 11. 训练逻辑 --------------------------
    UnFreeze_flag = False
    while True:
        batch_size = Freeze_batch_size if (Freeze_Train and not UnFreeze_flag) else Unfreeze_batch_size
        batch_size = int(batch_size)

        # 自适应学习率
        nbs = 16
        if optimizer_type == 'adam':
            lr_limit_max = 5e-4 if backbone != "xception" else 1e-4
            lr_limit_min = 3e-4 if backbone != "xception" else 1e-4
        else:
            lr_limit_max = 1e-1 if backbone != "xception" else 1e-1
            lr_limit_min = 5e-4 if backbone != "xception" else 5e-4

        Init_lr_fit = min(max((batch_size / nbs) * Init_lr, lr_limit_min), lr_limit_max)
        Min_lr_fit = min(max((batch_size / nbs) * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

        # 优化器
        if optimizer_type == 'adam':
            optimizer = optim.Adam(
                model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay
            )
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(
                model.parameters(), Init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器类型：{optimizer_type}")

        # 学习率调度器
        lr_scheduler_func = get_lr_scheduler(
            lr_decay_type=lr_decay_type,
            lr=Init_lr_fit,
            min_lr=Min_lr_fit,
            total_iters=UnFreeze_Epoch - Init_Epoch
        )

        # 计算迭代次数
        epoch_step = num_train // batch_size
        epoch_step_val = num_val // batch_size
        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError(f"batch size过大，迭代次数为0")

        # 数据集加载器（核心：传入动态读取的类别颜色）
        train_dataset = DeeplabDataset(
            annotation_lines=train_lines,
            input_shape=input_shape,
            num_classes=num_classes,
            split='train',
            dataset_config=dataset_cfg,
            classes_color=classes_color,  # 动态传参
            debug=True
        )
        val_dataset = DeeplabDataset(
            annotation_lines=val_lines,
            input_shape=input_shape,
            num_classes=num_classes,
            split='val',
            dataset_config=dataset_cfg,
            classes_color=classes_color,  # 动态传参
        )

        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset,
                                                                        shuffle=True) if distributed else None
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset,
                                                                      shuffle=False) if distributed else None
        shuffle = not distributed

        gen = DataLoader(
            train_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers,
            pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
            sampler=train_sampler, worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed)
        )
        gen_val = DataLoader(
            val_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers,
            pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
            sampler=val_sampler, worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed)
        )

        # 评估回调
        eval_callback = EvalCallback(
            net=model, input_shape=input_shape, num_classes=num_classes,
            image_ids=val_lines, val_image_dir=dataset_cfg["val_images"],
            val_label_dir=dataset_cfg["val_labels"], log_dir=exp_dir,
            cuda=Cuda, eval_flag=eval_flag, period=eval_period
        ) if (local_rank == 0 and eval_flag) else None

        # 冻结主干训练
        if Freeze_Train and not UnFreeze_flag:
            for param in model.backbone.parameters():
                param.requires_grad = False
            if local_rank == 0:
                print(f"\n======================= 冻结主干训练（Epoch {Init_Epoch} ~ {Freeze_Epoch - 1}）=======================")

        # 遍历epoch训练
        for epoch in range(Init_Epoch, UnFreeze_Epoch):
            # 解冻逻辑
            if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
                for param in model.backbone.parameters():
                    param.requires_grad = True
                UnFreeze_flag = True
                if local_rank == 0:
                    print(f"\n======================= 解冻全网络训练（Epoch {Freeze_Epoch} ~ {UnFreeze_Epoch - 1}）=======================")

            if distributed:
                train_sampler.set_epoch(epoch)

            # 更新学习率
            set_optimizer_lr(optimizer, lr_scheduler_func, epoch - Init_Epoch)

            # 训练一个epoch
            fit_one_epoch(
                model_train=model_train, model=model, loss_history=loss_history,
                eval_callback=eval_callback, optimizer=optimizer, epoch=epoch,
                epoch_step=epoch_step, epoch_step_val=epoch_step_val,
                gen=gen, gen_val=gen_val, Epoch=UnFreeze_Epoch,
                cuda=Cuda, dice_loss=dice_loss, focal_loss=focal_loss,
                cls_weights=cls_weights, num_classes=num_classes,
                fp16=fp16, scaler=scaler, save_period=save_period,
                save_dir=exp_dir, local_rank=local_rank,
                epochs_save_dir=epochs_dir
            )

            if distributed:
                dist.barrier()

        if UnFreeze_flag and epoch >= UnFreeze_Epoch - 1:
            break

    if local_rank == 0 and loss_history is not None:
        loss_history.writer.close()
        print(f"\n训练完成！实验目录：{exp_dir}")