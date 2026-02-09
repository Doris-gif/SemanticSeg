import os
import csv  # 新增：导入CSV模块用于写入损失文件

import torch
from nets.deeplabv3_training import (CE_Loss, Dice_loss, Focal_Loss,
                                     weights_init)
from tqdm import tqdm

from utils.utils import get_lr
from utils.utils_metrics import f_score


# 新增参数：epochs_save_dir（每轮损失CSV的保存目录）
def fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen,
                  gen_val, Epoch, cuda, dice_loss, focal_loss, cls_weights, num_classes, \
                  fp16, scaler, save_period, save_dir, local_rank=0, epochs_save_dir=None):
    total_loss = 0
    total_f_score = 0

    val_loss = 0
    val_f_score = 0

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)
    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        imgs, pngs, labels = batch

        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)
        # ----------------------#
        #   清零梯度
        # ----------------------#
        optimizer.zero_grad()
        if not fp16:
            # ----------------------#
            #   前向传播
            # ----------------------#
            outputs = model_train(imgs)
            # ----------------------#
            #   计算损失
            # ----------------------#
            if focal_loss:
                loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
            else:
                loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels)
                loss = loss + main_dice

            with torch.no_grad():
                # -------------------------------#
                #   计算f_score
                # -------------------------------#
                _f_score = f_score(outputs, labels)

            # ----------------------#
            #   反向传播
            # ----------------------#
            loss.backward()
            optimizer.step()
        else:
            from torch.cuda.amp import autocast
            with autocast():
                # ----------------------#
                #   前向传播
                # ----------------------#
                outputs = model_train(imgs)
                # ----------------------#
                #   计算损失
                # ----------------------#
                if focal_loss:
                    loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
                else:
                    loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

                if dice_loss:
                    main_dice = Dice_loss(outputs, labels)
                    loss = loss + main_dice

                with torch.no_grad():
                    # -------------------------------#
                    #   计算f_score
                    # -------------------------------#
                    _f_score = f_score(outputs, labels)

            # ----------------------#
            #   反向传播
            # ----------------------#
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item()
        total_f_score += _f_score.item()

        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1),
                                'f_score': total_f_score / (iteration + 1),
                                'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch 【{epoch + 1}/{Epoch}】', postfix=dict, mininterval=0.3)

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels = batch
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

            # ----------------------#
            #   前向传播
            # ----------------------#
            outputs = model_train(imgs)
            # ----------------------#
            #   计算损失
            # ----------------------#
            if focal_loss:
                loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
            else:
                loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

            if dice_loss:
                main_dice = Dice_loss(outputs, labels)
                loss = loss + main_dice
            # -------------------------------#
            #   计算f_score
            # -------------------------------#
            _f_score = f_score(outputs, labels)

            val_loss += loss.item()
            val_f_score += _f_score.item()

            if local_rank == 0:
                pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1),
                                    'f_score': val_f_score / (iteration + 1),
                                    'lr': get_lr(optimizer)})
                pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Validation')

        # -------------------------- 新增：计算该轮平均指标并生成CSV --------------------------
        current_epoch = epoch + 1  # 当前轮次（从1开始）
        # 计算平均损失和平均F-score
        avg_train_loss = total_loss / epoch_step
        avg_val_loss = val_loss / epoch_step_val
        avg_train_fscore = total_f_score / epoch_step
        avg_val_fscore = val_f_score / epoch_step_val

        # 1. 定义CSV文件名和路径（如：epochs/epoch_1_loss.csv）
        csv_filename = f"epoch_{current_epoch}_loss.csv"
        csv_path = os.path.join(epochs_save_dir, csv_filename)

        # 2. 写入CSV文件（表头+数据）
        with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
            csv_writer = csv.writer(csv_file)
            # 表头：轮次、训练损失、验证损失、训练F-score、验证F-score
            csv_writer.writerow(["epoch", "train_loss", "val_loss", "avg_loss", "train_f_score", "val_f_score"])
            # 数据：当前轮次的指标
            csv_writer.writerow([current_epoch, round(avg_train_loss, 4), round(avg_val_loss, 4),
                                  round((avg_train_loss+avg_val_loss)/2, 4), round(avg_train_fscore, 4), round(avg_val_fscore, 4)])

        #print(f"第{current_epoch}轮损失已保存至：{csv_path}")  # 打印保存路径，方便查看
        # -----------------------------------------------------------------------------------

        loss_history.append_loss(current_epoch, avg_train_loss, avg_val_loss)
        eval_callback.on_epoch_end(current_epoch, model_train)
        print(f'Epoch: 【{current_epoch}/{Epoch}】')
        print(f'Total Loss: {avg_train_loss:.3f} || Val Loss: {avg_val_loss:.3f} ')

        # -----------------------------------------------#
        #   保存权值（路径为实验目录下的weights子目录）
        # -----------------------------------------------#
        weights_save_dir = os.path.join(save_dir, "weights")


        # 保存最佳权重
        if len(loss_history.val_loss) <= 1 or avg_val_loss <= min(loss_history.val_loss):
            #print('Save best model to best_epoch_weights.pth')
            torch.save(model.state_dict(), os.path.join(weights_save_dir, "best_epoch_weights.pth"))

        # 保存最后一轮权重
        torch.save(model.state_dict(), os.path.join(weights_save_dir, "last_epoch_weights.pth"))
