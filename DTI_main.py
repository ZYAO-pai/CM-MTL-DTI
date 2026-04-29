# -*- coding: utf-8 -*-

import random, os
from datetime import datetime
from dataset import CustomDataSet, collate_fn
from model import AttentionDTA
from torch.utils.data import DataLoader
from prefetch_generator import BackgroundGenerator
from tqdm import tqdm, trange
from tensorboardX import SummaryWriter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, accuracy_score, \
    precision_score, recall_score, roc_curve, auc, average_precision_score
import argparse
import logging
from transformers import get_linear_schedule_with_warmup
from loss import SupConLoss

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
stream_handler = logging.StreamHandler()
logger.addHandler(stream_handler)


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def get_loss_function():
    return nn.CrossEntropyLoss()


def get_kfold_data(i, datasets, k=5):
    fold_size = len(datasets) // k
    val_start = i * fold_size
    if i != k - 1 and i != 0:
        val_end = (i + 1) * fold_size
        validset = datasets[val_start:val_end]
        trainset = datasets[:val_start] + datasets[val_end:]
    elif i == 0:
        val_end = fold_size
        validset = datasets[val_start:val_end]
        trainset = datasets[val_end:]
    else:
        validset = datasets[val_start:]
        trainset = datasets[:val_start]
    return trainset, validset


def shuffle_dataset(dataset, seed):
    np.random.seed(seed)
    np.random.shuffle(dataset)
    return dataset


def train(model, train_data_loader, eval_data_loader, test_data_loader, args):
    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(args.output_dir)

    criterion = get_loss_function()
    supcon = SupConLoss(temperature=0.07)
    lambda_con = getattr(args, 'lambda_con', 0.01)
    lambda_xmr = getattr(args, 'lambda_xmr', 0.2)
    lambda_gsc = getattr(args, 'lambda_gsc', 0.1)

    t_total = len(train_data_loader) // args.gradient_accumulation_steps * args.epochs
    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=args.adam_epsilon)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=args.adam_epsilon, weight_decay=args.weight_decay)

    if 0 < args.warmup_steps < 1:
        args.warmup_steps = int(args.warmup_steps * t_total)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total
    )

    train_iterator = trange(0, int(args.epochs), desc="Epoch", disable=False)
    patience = 0
    best_score = 0.0
    global_step = 0

    for epoch in train_iterator:
        local_steps = 0
        tr_loss = 0.0
        model.train()
        epoch_iterator = tqdm(BackgroundGenerator(train_data_loader), total=len(train_data_loader), desc="training")

        for step, data in enumerate(epoch_iterator):
            compounds, atom, node, edge, attr, proteins, compound_mask, protein_mask, labels = [d.cuda() for d in data]
            output = model.forward(compounds, proteins, atom, node, edge, attr, compound_mask, protein_mask)

            # ----- 分类主损失 -----
            if isinstance(output, (list, tuple)):
                logits, z = output[0], output[1]
            else:
                logits, z = output, None
            loss = criterion(logits, labels.long())

            # ----- 监督式对比（可选） -----
            if (z is not None) and (lambda_con is not None) and (lambda_con > 0):
                try:
                    z2 = F.dropout(z.detach(), p=0.2, training=True)
                    features = torch.stack([z, z2], dim=1)
                    loss_con = supcon(features, labels)
                    loss = loss + lambda_con * loss_con
                except Exception:
                    pass

            # ----- 辅助返回（XMR + GSC） -----
            aux = None
            if isinstance(output, (list, tuple)) and len(output) >= 3:
                aux = output[2]

            # XMR 重构损失（可选）
            if aux is not None and ('drug_logits' in aux) and (lambda_xmr is not None) and (lambda_xmr > 0):
                L_xmr = 0.0
                if aux['drug_mask'].any():
                    drug_logits_flat = aux['drug_logits'][aux['drug_mask']]
                    drug_targets_flat = aux['drug_targets'][aux['drug_mask']]
                    L_xmr += F.cross_entropy(drug_logits_flat, drug_targets_flat, ignore_index=0)
                if aux['prot_mask'].any():
                    prot_logits_flat = aux['prot_logits'][aux['prot_mask']]
                    prot_targets_flat = aux['prot_targets'][aux['prot_mask']]
                    L_xmr += F.cross_entropy(prot_logits_flat, prot_targets_flat, ignore_index=0)
                loss = loss + lambda_xmr * L_xmr

            # GSC 一致性损失（g vs s 的余弦）
            if aux is not None and ('g_repr' in aux) and ('s_repr' in aux) and (lambda_gsc is not None) and (
                    lambda_gsc > 0):
                g = aux['g_repr']
                s = aux['s_repr']
                g_n = F.normalize(g, dim=1)
                s_n = F.normalize(s, dim=1)
                cos = (g_n * s_n).sum(dim=1)
                L_gsc = (1.0 - cos).mean()
                loss = loss + lambda_gsc * L_gsc

            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps

            loss.backward()
            tr_loss += loss.item()

            # if (step + 1) % args.gradient_accumulation_steps == 0:
            #     torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if (step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                model.zero_grad()
                global_step += 1
                local_steps += 1
                epoch_iterator.set_postfix(Loss=tr_loss / local_steps)

        # ---- logging & eval ----
        writer.add_scalar("train_loss", tr_loss / max(1, local_steps), global_step)
        valid_results = evaluate(model, eval_data_loader, args)
        test_results = inference(model, test_data_loader, args)

        for key, value in valid_results.items():
            writer.add_scalar("eval_{}".format(key), value, global_step)
        for key, value in test_results.items():
            writer.add_scalar("test_{}".format(key), value, global_step)
            logger.info(f"Epoch {epoch + 1} Test Set: {key}, {value}")
        writer.add_scalar("lr", scheduler.get_last_lr()[0], global_step)
        writer.add_scalar("loss", tr_loss / max(1, local_steps), global_step)

        if valid_results['auc'] > best_score:
            patience = 0
            best_score = valid_results['auc']
            torch.save(model.state_dict(), args.output_dir + 'valid_best_checkpoint.pth')
        else:
            patience += 1
            if patience == args.patience:
                break

    writer.flush()
    writer.close()
    return global_step, tr_loss / max(1, local_steps)


def evaluate(model, data_loader, args):
    criterion = get_loss_function()
    total_preds = []
    total_labels = []
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for _, data in tqdm(enumerate(BackgroundGenerator(data_loader)), total=len(data_loader), desc="evaluate"):
            compounds, atom, node, edge, attr, proteins, compound_mask, protein_mask, labels = [d.cuda() for d in data]
            output = model.forward(compounds, proteins, atom, node, edge, attr, compound_mask, protein_mask)
            predicts = output[0] if isinstance(output, (list, tuple)) else output
            loss = criterion(predicts, labels.long())
            total_loss += loss.item()
            total_preds.append(predicts.cpu())
            total_labels.append(labels.cpu())

    total_preds = torch.cat(total_preds, 0).numpy()
    total_labels = torch.cat(total_labels, 0).numpy()
    preds_classes = np.argmax(total_preds, axis=1)
    acc_valid = accuracy_score(total_labels, preds_classes)
    auc_valid = roc_auc_score(total_labels, total_preds[:, 1])
    aucpr_valid = average_precision_score(total_labels, total_preds[:, 1])
    return {'loss': total_loss / len(data_loader), 'acc': acc_valid, 'auc': auc_valid, 'aucpr': aucpr_valid}


def inference(model, data_loader, args, state="Train", save=True):
    # 评估不启用 XMR/GSC，仅保持和你原逻辑一致（含可选 SupCon）
    criterion = get_loss_function()
    # supcon = SupConLoss(temperature=0.07)
    # lambda_con = getattr(args, 'lambda_con', 0.1)
    supcon = SupConLoss(temperature=args.tau)
    lambda_con = args.lambda_con
    lambda_xmr = args.lambda_xmr
    lambda_gsc = args.lambda_gsc

    model.eval()
    total_loss = 0
    total_preds = []
    total_labels = []
    with torch.no_grad():
        for _, data in tqdm(enumerate(BackgroundGenerator(data_loader)), total=len(data_loader), desc='test'):
            compounds, atom, node, edge, attr, proteins, compound_mask, protein_mask, labels = [d.cuda() for d in data]
            output = model.forward(compounds, proteins, atom, node, edge, attr, compound_mask, protein_mask)
            predicts = output[0] if isinstance(output, (list, tuple)) else output
            loss = criterion(predicts, labels.long())

            if isinstance(output, (list, tuple)):
                logits, z = output[0], output[1]
            else:
                logits, z = output, None
            loss_ce = criterion(logits, labels.long())
            loss = loss_ce
            if (z is not None) and (lambda_con is not None) and (lambda_con > 0):
                try:
                    z2 = F.dropout(z.detach(), p=0.2, training=True)
                    features = torch.stack([z, z2], dim=1)
                    loss_con = supcon(features, labels)
                    loss = loss + lambda_con * loss_con
                except Exception:
                    pass

            total_loss += loss.item()
            total_preds.append(predicts.cpu())
            total_labels.append(labels.cpu())

    total_preds = torch.cat(total_preds, 0).numpy()
    total_labels = torch.cat(total_labels, 0).numpy()
    preds_classes = np.argmax(total_preds, axis=1)
    acc_test = accuracy_score(total_labels, preds_classes)
    auc_test = roc_auc_score(total_labels, total_preds[:, 1])
    aucpr_test = average_precision_score(total_labels, total_preds[:, 1])
    precision = precision_score(total_labels, preds_classes)
    recall = recall_score(total_labels, preds_classes)
    if save:
        os.makedirs(args.save_path, exist_ok=True)
        with open(os.path.join(args.save_path, f"{args.dataset}_stable_{state}_prediction.txt"), 'a') as f:
            for (label, pred) in zip(total_labels, total_preds):
                f.write(f"{label} {pred}\n")

    return {'loss': total_loss / len(data_loader), 'acc': acc_test, 'auc': auc_test, 'aucpr': aucpr_test,
            'precision': precision, 'recall': recall}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='KIBA',
                        help='dataset name: Davis, Metz, KIBA')  # Bank、Davis、KIBA
    parser.add_argument('--data_path', type=str, default='./datasets/', help='data path')
    # parser.add_argument('--lr', type=float, default=3e-4, help='learning rate')
    # parser.add_argument('--max_grad_norm', type=float, default=1.0, help='max grad norm')

    parser.add_argument('--lr', type=float, default=3e-4, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-2, help='AdamW weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='max grad norm')

    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='gradient accumulation steps')

    # parser.add_argument('--warmup_steps', type=int, default=500, help='warmup steps')
    parser.add_argument('--warmup_steps', type=float, default=0.1, help='warmup ratio (0~1) or steps if >=1')

    parser.add_argument('--adam_epsilon', type=float, default=1e-8, help='adam epsilon')

    # parser.add_argument('--train_batch_size', type=int, default=64, help='train batch size')
    # parser.add_argument('--head_num', type=int, default=2, help='head num')
    parser.add_argument('--train_batch_size', type=int, default=64, help='train batch size')
    parser.add_argument('--head_num', type=int, default=8, help='head num')

    parser.add_argument('--conv', type=int, default=64, help='conv')
    parser.add_argument('--epochs', type=int, default=50, help='epochs to train')
    parser.add_argument('--patience', type=int, default=25, help='early stop patience')
    parser.add_argument('--k_fold', type=int, default=5, help='k-fold')
    parser.add_argument('--seed', type=int, default=4321, help='random seed')
    parser.add_argument('--num_workers', type=int, default=4, help='num workers')
    parser.add_argument('--save_path', type=str, default='./Results/', help='save path')
    parser.add_argument('--log_path', type=str, default='./Results/', help='log path')
    parser.add_argument('--log_file', type=str, default='log.txt', help='log file')

    parser.add_argument('--model', type=str, default='AttentionDTA', help='model name')
    # parser.add_argument('--lambda_con', type=float, default=0.01, help='weight for supervised contrastive loss')

    parser.add_argument('--lambda_con', type=float, default=0.1, help='weight for supervised contrastive loss')
    parser.add_argument('--tau', type=float, default=0.07, help='temperature for SupConLoss')

    # ------ XMR 超参（按需开启） ------
    # parser.add_argument('--lambda_xmr', type=float, default=0.2, help='weight for XMR loss (set >0 to enable)')
    # parser.add_argument('--xmr_prob',   type=float, default=0.15, help='mask probability per sequence')

    parser.add_argument('--lambda_xmr', type=float, default=0.1, help='weight for XMR loss (0 to disable)')
    parser.add_argument('--xmr_prob', type=float, default=0.15, help='mask probability per sequence')

    # ------ Graph–Sequence Consistency ------
    # parser.add_argument('--lambda_gsc', type=float, default=0.1, help='weight for graph-sequence consistency')
    parser.add_argument('--lambda_gsc', type=float, default=0.1,
                        help='weight for graph-sequence consistency (0 to disable)')

    args = parser.parse_args()

    # results dir
    args.save_path = f'Results/{args.dataset}/lr_{args.lr}/size_{args.train_batch_size}/h1_{args.head_num}/conv_{args.conv}'
    os.makedirs(args.save_path, exist_ok=True)

    file_handler = logging.FileHandler(f'{args.save_path}/results.log')
    logger.addHandler(file_handler)

    logger.info(args)
    set_seed(args)

    logger.info("Train in {}".format(args.dataset))
    with open(os.path.join(args.data_path, f"{args.dataset}.txt"), 'r') as f:
        cpi_list = f.read().strip().split('\n')
    logger.info("load finished")
    logger.info("data shuffle")
    dataset = shuffle_dataset(cpi_list, args.seed)

    acc_List, auc_List, aupr_List, precision_List, recall_List = [], [], [], [], []
    for i_fold in range(args.k_fold):
        args.output_dir = f"{args.save_path}/{i_fold + 1}_Fold/"
        os.makedirs(args.output_dir, exist_ok=True)
        logger.info('*' * 25);
        logger.info('第' + str(i_fold + 1) + '折');
        logger.info('*' * 25)

        trainset, testset = get_kfold_data(i_fold, dataset, k=args.k_fold)
        TVdataset = CustomDataSet(trainset)
        test_dataset = CustomDataSet(testset)
        TVdataset_len = len(TVdataset)
        valid_size = int(0.2 * TVdataset_len)
        train_size = TVdataset_len - valid_size
        train_dataset, valid_dataset = torch.utils.data.random_split(TVdataset, [train_size, valid_size])

        train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True,
                                  num_workers=args.num_workers, collate_fn=collate_fn)
        valid_loader = DataLoader(valid_dataset, batch_size=args.train_batch_size, shuffle=False,
                                  num_workers=args.num_workers, collate_fn=collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=args.train_batch_size, shuffle=False,
                                 num_workers=args.num_workers, collate_fn=collate_fn)

        model = AttentionDTA(head_num=args.head_num, conv=args.conv, xmr_prob=args.xmr_prob).cuda()

        global_step, tr_loss = train(model, train_loader, valid_loader, test_loader, args)
        logger.info(f"global_step = {global_step}, average loss = {tr_loss}")

        torch.save(model.state_dict(), args.output_dir + 'stable_checkpoint.pth')
        model.load_state_dict(torch.load(args.output_dir + "valid_best_checkpoint.pth"))

        test_results = inference(model, test_loader, args, state='Test')
        logger.info("results on {}th fold\n".format(i_fold + 1))
        logger.info("Test: " + str(test_results))
        acc_List.append(test_results['acc']);
        auc_List.append(test_results['auc']);
        aupr_List.append(test_results['aucpr'])
        precision_List.append(test_results['precision']);
        recall_List.append(test_results['recall'])

    logger.info('The results on {}:'.format(args.dataset))
    logger.info('acc(std):{:.4f}({:.4f})'.format(np.mean(acc_List), np.var(acc_List)))
    logger.info('auc(std):{:.4f}({:.4f})'.format(np.mean(auc_List), np.var(auc_List)))
    logger.info('aupr(std):{:.4f}({:.4f})'.format(np.mean(aupr_List), np.var(aupr_List)))
    logger.info('precision(std):{:.4f}({:.4f})'.format(np.mean(precision_List), np.var(precision_List)))
    logger.info('recall(std):{:.4f}({:.4f})'.format(np.mean(recall_List), np.var(recall_List)))