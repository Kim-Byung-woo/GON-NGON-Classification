#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-attention fusion training code extracted from the study notebook.
Requires preprocessed paired images, a local fold CSV and histogram_matching.py.
No study data or notebook outputs are included.
"""
import argparse
import os
import time
import gc
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import numpy as np
import pandas as pd
import PIL.Image
from sklearn.model_selection import train_test_split

# Hyperparameters from the original training notebook
LEARNING_RATE = 1e-5
BATCH_SIZE = 16
NUM_EPOCHS = 100
NUM_CLASSES = 2
NUM_FOLDS = 5
INPUT_SIZE = 512
AUX_RNFL_WEIGHT = 0.2
AUX_FD_WEIGHT = 0.2

# ## Dataset (Dual Input: RNFL + Fd)

class Dataset(torch.utils.data.Dataset):
    def __init__(self, data_file, root_dir, rnfl_transform=None, fd_transform=None):
        self.data_file = data_file
        self.root_dir = root_dir
        self.rnfl_transform = rnfl_transform
        self.fd_transform = fd_transform

        if '_1' in data_file[0]:
            self.label = 0  # gon
        else:
            self.label = 1  # ngon

    def __len__(self):
        return len(self.data_file)

    def __getitem__(self, index):
        dir_rnfl = os.path.join(self.root_dir, 'inscribe_rect_fix', 'RNFL photo', 'png')
        path_rnfl = os.path.join(dir_rnfl, self.data_file[index])
        img_rnfl = PIL.Image.open(path_rnfl)

        if self.rnfl_transform:
            img_rnfl = self.rnfl_transform(img_rnfl)
        else:
            print('none rnfl_transform')

        dir_fd = os.path.join(self.root_dir, 'optic_disc', 'Fd photo', 'png')
        path_fd = os.path.join(dir_fd, self.data_file[index])
        img_fd = PIL.Image.open(path_fd)

        # BGR에서 RGB로 변환
        img_fd_np = np.array(img_fd)
        img_fd_np_rgb = img_fd_np[:, :, ::-1]
        img_fd = PIL.Image.fromarray(img_fd_np_rgb)

        if self.fd_transform:
            img_fd = self.fd_transform(img_fd)
        else:
            print('none fd_transform')

        return img_rnfl, img_fd, self.label, path_rnfl, path_fd

# ## Custom Transform (Histogram Matching)


class HistogramMatchingTransform:
    def __init__(self, target_mean):
        self.target_mean = target_mean

    def __call__(self, img):
        from histogram_matching import color_adjustment
        adjusted_img_cv = color_adjustment(np.array(img), target_mean=self.target_mean)
        return PIL.Image.fromarray(adjusted_img_cv)


# ## Transforms


train_rnfl_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor()
])

train_fd_transform = torchvision.transforms.Compose([
    HistogramMatchingTransform(target_mean=[124.71, 153.25, 167.91]),
    torchvision.transforms.Resize(600),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.RandomVerticalFlip(),
    torchvision.transforms.RandomRotation(degrees=15),
    torchvision.transforms.RandomResizedCrop(size=INPUT_SIZE, scale=(0.8, 1.0)),
    torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    torchvision.transforms.ToTensor()
])

valid_rnfl_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    torchvision.transforms.ToTensor()
])

valid_fd_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    HistogramMatchingTransform(target_mean=[124.71, 153.25, 167.91]),
    torchvision.transforms.ToTensor()
])

# ## Model: DenseNet121 + ResNet34 + Cross Attention


class CrossAttention(nn.Module):
    def __init__(self, feature_dim, temperature=0.1, use_norm=False):
        super().__init__()
        self.to_q = nn.Linear(feature_dim, feature_dim)
        self.to_k = nn.Linear(feature_dim, feature_dim)
        self.to_v = nn.Linear(feature_dim, feature_dim)

        self.temperature = temperature
        self.use_norm = use_norm

        self.register_buffer('scale', torch.tensor(feature_dim, dtype=torch.float).sqrt())

        if use_norm:
            self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x1, x2):
        Q = self.to_q(x1)
        K = self.to_k(x2)
        V = self.to_v(x2)

        scores = (Q * K) / (self.scale * self.temperature)
        weights = torch.softmax(scores, dim=1)
        attended = weights * V

        output = attended + x1

        if self.use_norm:
            output = self.norm(output)

        return output


class DenseNetResNetWithCrossAttention(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # DenseNet121 backbone: RNFL
        self.densenet = torchvision.models.densenet121(
            weights=None
        )
        d_dim = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Identity()

        # ResNet34 backbone: Fundus
        self.resnet = torchvision.models.resnet34(
            weights=None
        )
        r_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        # Fundus feature dimension을 RNFL feature와 동일하게 변환
        self.adapter = None
        if r_dim != d_dim:
            self.adapter = nn.Linear(r_dim, d_dim)

        # 기존 Cross-Attention 유지
        self.cross_attention = CrossAttention(d_dim)

        # 최종 Fusion classifier
        self.fc = nn.Linear(d_dim, num_classes)

        # 추가: 각 modality의 auxiliary classifier
        self.rnfl_fc = nn.Linear(d_dim, num_classes)
        self.fd_fc = nn.Linear(d_dim, num_classes)

    def forward(self, x1, x2):
        # Modality-specific features
        f1 = self.densenet(x1)  # RNFL
        f2 = self.resnet(x2)    # Fundus

        if self.adapter is not None:
            f2 = self.adapter(f2)

        # 기존 Cross-Attention
        combined = self.cross_attention(f1, f2)

        # 최종 Fusion prediction
        fusion_logits = self.fc(combined)

        # Auxiliary predictions
        rnfl_logits = self.rnfl_fc(f1)
        fd_logits = self.fd_fc(f2)

        return fusion_logits, rnfl_logits, fd_logits

# ## EarlyStopping


class EarlyStopping:
    """주어진 patience 이후로 validation loss가 개선되지 않으면 학습을 조기 중지"""
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf  # 수정: np.Inf -> np.inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# ## 학습 함수 (Dual Input 대응)
# 
# **수정 사항:**
# - 정확도 계산: `(pred >= 0.5)` → `pred == train_y` 직접 비교
# - `model.train()` / `model.eval()` 위치 정리


def fit(
    model,
    criterion,
    optimizer,
    epochs,
    train_loader,
    valid_loader,
    fold,
    device,
    output_dir
):
    train_losses = []
    train_accuracies = []
    valid_losses = []
    valid_accuracies = []

    early_stopping = EarlyStopping(
        patience=20,
        verbose=True,
        path=str(output_dir / f'cross_attention_fold_{fold:02d}_checkpoint.pt')
    )

    for epoch in range(epochs):
        start = time.time()

        # ==================================================
        # Train
        # ==================================================
        model.train()

        train_fusion_loss = 0.0
        train_total_loss = 0.0
        train_correct = 0

        for rnfl_img, fd_img, label, _r, _f in train_loader:
            train_x_rnfl = rnfl_img.to(device)
            train_x_fd = fd_img.to(device)
            train_y = label.to(device)

            optimizer.zero_grad()

            # 모델 출력 3개
            fusion_logits, rnfl_logits, fd_logits = model(
                train_x_rnfl,
                train_x_fd
            )

            # 최종 Fusion loss
            fusion_loss = criterion(
                fusion_logits,
                train_y
            )

            # Modality-specific auxiliary losses
            rnfl_loss = criterion(
                rnfl_logits,
                train_y
            )

            fd_loss = criterion(
                fd_logits,
                train_y
            )

            # 최종 학습 loss
            total_loss = (
                fusion_loss
                + AUX_RNFL_WEIGHT * rnfl_loss
                + AUX_FD_WEIGHT * fd_loss
            )

            total_loss.backward()
            optimizer.step()

            # 성능은 최종 Fusion 출력으로 계산
            pred = torch.argmax(
                fusion_logits,
                dim=1
            )

            train_fusion_loss += fusion_loss.item()
            train_total_loss += total_loss.item()

            train_correct += (
                pred == train_y
            ).sum().item()

        # ==================================================
        # Validation
        # ==================================================
        model.eval()

        valid_fusion_loss = 0.0
        valid_total_loss = 0.0
        valid_correct = 0

        with torch.no_grad():
            for rnfl_img, fd_img, label, _r, _f in valid_loader:
                valid_x_rnfl = rnfl_img.to(device)
                valid_x_fd = fd_img.to(device)
                valid_y = label.to(device)

                fusion_logits, rnfl_logits, fd_logits = model(
                    valid_x_rnfl,
                    valid_x_fd
                )

                fusion_loss = criterion(
                    fusion_logits,
                    valid_y
                )

                rnfl_loss = criterion(
                    rnfl_logits,
                    valid_y
                )

                fd_loss = criterion(
                    fd_logits,
                    valid_y
                )

                total_loss = (
                    fusion_loss
                    + AUX_RNFL_WEIGHT * rnfl_loss
                    + AUX_FD_WEIGHT * fd_loss
                )

                pred = torch.argmax(
                    fusion_logits,
                    dim=1
                )

                valid_fusion_loss += fusion_loss.item()
                valid_total_loss += total_loss.item()

                valid_correct += (
                    pred == valid_y
                ).sum().item()

        # ==================================================
        # Epoch results
        # ==================================================
        train_acc = (
            train_correct
            / len(train_loader.dataset)
        )

        valid_acc = (
            valid_correct
            / len(valid_loader.dataset)
        )

        mean_train_fusion_loss = (
            train_fusion_loss
            / len(train_loader)
        )

        mean_train_total_loss = (
            train_total_loss
            / len(train_loader)
        )

        mean_valid_fusion_loss = (
            valid_fusion_loss
            / len(valid_loader)
        )

        mean_valid_total_loss = (
            valid_total_loss
            / len(valid_loader)
        )

        print(
            f'{time.time() - start:.3f} sec : '
            f'[Fold {fold} | Epoch {epoch + 1}/{epochs}]\n'
            f'Train fusion loss: {mean_train_fusion_loss:.4f}, '
            f'total loss: {mean_train_total_loss:.4f}, '
            f'acc: {train_acc * 100:.3f}%\n'
            f'Valid fusion loss: {mean_valid_fusion_loss:.4f}, '
            f'total loss: {mean_valid_total_loss:.4f}, '
            f'acc: {valid_acc * 100:.3f}%'
        )

        # 그래프와 best epoch는 최종 Fusion loss 기준
        train_losses.append(mean_train_fusion_loss)
        train_accuracies.append(train_acc)

        valid_losses.append(mean_valid_fusion_loss)
        valid_accuracies.append(valid_acc)

        # Auxiliary loss가 아니라 최종 Fusion loss로 checkpoint 선택
        early_stopping(
            mean_valid_fusion_loss,
            model
        )

        if early_stopping.early_stop:
            print('Early stopping')
            break

    return (
        train_accuracies,
        valid_accuracies,
        train_losses,
        valid_losses
    )

def main():
    parser = argparse.ArgumentParser(description="Train the cross-attention fusion model on predefined folds.")
    parser.add_argument('--data-dir', required=True, type=Path, help='Root directory of local preprocessed image pairs')
    parser.add_argument('--csv-path', required=True, type=Path, help='Local CSV defining the original fold assignments')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'), help='New directory for local checkpoints')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:0')
    args = parser.parse_args()
    data_dir = str(args.data_dir.resolve())
    csv_path = args.csv_path.resolve()
    output_dir = args.output_dir.resolve()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    # Fail early if the original custom dependency has not been supplied.
    from histogram_matching import color_adjustment  # noqa: F401
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f'Device: {device}')
    # 전체 데이터 로드
    df_all = pd.read_csv(csv_path, encoding='utf-8-sig')
    required = {'PID_IDX', 'Target', 'Issue', 'Fold'}
    if not required.issubset(df_all.columns):
        raise ValueError(f'Missing CSV columns: {required - set(df_all.columns)}')
    print(f'Data shape: {df_all.shape}')

    # 5-Fold 결과 저장
    fold_results = {}

    for FOLD in range(NUM_FOLDS):
        print('=' * 80)
        print(f'  FOLD {FOLD} / {NUM_FOLDS - 1}')
        print('=' * 80)

        # ------------------------------------------------------------------
        # 1) 데이터 분할
        # ------------------------------------------------------------------
        df_tvt = df_all[df_all['Fold'] != FOLD].copy()
        print(f'Fold {FOLD} 제외 후 데이터: {df_tvt.shape}')

        x_train, x_valid, y_train, y_valid = train_test_split(
            df_tvt['PID_IDX'], df_tvt['Target'],
            test_size=0.2, stratify=df_tvt['Target'],
            shuffle=True, random_state=777
        )

        unique, counts = np.unique(y_train, return_counts=True)
        print(f'Train: {dict(zip(unique, counts))}, ratio: {counts[1] / counts[0]:.3f}')
        unique, counts = np.unique(y_valid, return_counts=True)
        print(f'Valid: {dict(zip(unique, counts))}, ratio: {counts[1] / counts[0]:.3f}')

        df_tvt['tvt'] = 'test'
        for idx_ in range(len(x_train)):
            pid_idx = x_train.iloc[idx_]
            df_tvt.loc[df_tvt['PID_IDX'] == pid_idx, 'tvt'] = 'train'
        for idx_ in range(len(x_valid)):
            pid_idx = x_valid.iloc[idx_]
            df_tvt.loc[df_tvt['PID_IDX'] == pid_idx, 'tvt'] = 'valid'

        train_gon_files = [f'{i:04d}_1.png' for i in df_tvt.loc[
            (df_tvt['tvt'] == 'train') & (df_tvt['Target'] == 1) & (df_tvt['Issue'] == 0), 'PID_IDX']]
        train_ngon_files = [f'{i:04d}_2.png' for i in df_tvt.loc[
            (df_tvt['tvt'] == 'train') & (df_tvt['Target'] == 2) & (df_tvt['Issue'] == 0), 'PID_IDX']]
        valid_gon_files = [f'{i:04d}_1.png' for i in df_tvt.loc[
            (df_tvt['tvt'] == 'valid') & (df_tvt['Target'] == 1) & (df_tvt['Issue'] == 0), 'PID_IDX']]
        valid_ngon_files = [f'{i:04d}_2.png' for i in df_tvt.loc[
            (df_tvt['tvt'] == 'valid') & (df_tvt['Target'] == 2) & (df_tvt['Issue'] == 0), 'PID_IDX']]

        print(f'Train GON: {len(train_gon_files)}, Train NGON: {len(train_ngon_files)}')
        print(f'Valid GON: {len(valid_gon_files)}, Valid NGON: {len(valid_ngon_files)}')

        # ------------------------------------------------------------------
        # 2) Dataset & DataLoader
        # ------------------------------------------------------------------
        dataset_train = torch.utils.data.ConcatDataset([
            Dataset(train_gon_files, data_dir, rnfl_transform=train_rnfl_transform, fd_transform=train_fd_transform),
            Dataset(train_ngon_files, data_dir, rnfl_transform=train_rnfl_transform, fd_transform=train_fd_transform)
        ])
        dataset_valid = torch.utils.data.ConcatDataset([
            Dataset(valid_gon_files, data_dir, rnfl_transform=valid_rnfl_transform, fd_transform=valid_fd_transform),
            Dataset(valid_ngon_files, data_dir, rnfl_transform=valid_rnfl_transform, fd_transform=valid_fd_transform)
        ])

        # Train: WeightedRandomSampler
        lst_train_labels = np.array([0 if '_1' in i else 1 for i in train_gon_files + train_ngon_files])
        weight_arr = np.zeros_like(lst_train_labels, dtype=float)
        _, counts = np.unique(lst_train_labels, return_counts=True)
        for cls in range(len(_)):
            weight_arr = np.where(lst_train_labels == cls, 1.0 / counts[cls], weight_arr)

        train_sampler = torch.utils.data.sampler.WeightedRandomSampler(
            torch.DoubleTensor(weight_arr), len(weight_arr)
        )
        train_loader = torch.utils.data.DataLoader(
            dataset_train, batch_size=BATCH_SIZE, sampler=train_sampler
        )

        # [수정] Valid: WeightedRandomSampler 제거, shuffle=False
        valid_loader = torch.utils.data.DataLoader(
            dataset_valid, batch_size=BATCH_SIZE, shuffle=False
        )

        print(f'Train dataset: {len(dataset_train)}, Valid dataset: {len(dataset_valid)}')

        # Patient-image sample visualization omitted in this public extract.

        # ------------------------------------------------------------------
        # 3) 모델 초기화 (매 Fold마다 새로 생성)
        # ------------------------------------------------------------------
        model = DenseNetResNetWithCrossAttention(num_classes=NUM_CLASSES)
        model.to(device)

        class_weights = torch.tensor([1.0, 2.0], device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

        # ------------------------------------------------------------------
        # 4) 학습
        # ------------------------------------------------------------------
        train_acc, valid_acc, train_loss, valid_loss = fit(
            model, criterion, optimizer, NUM_EPOCHS,
            train_loader, valid_loader, FOLD, device, output_dir
        )

        # ------------------------------------------------------------------
        # 5) 결과 저장 & 시각화
        # ------------------------------------------------------------------
        best_valid_loss = min(valid_loss)
        best_epoch = valid_loss.index(best_valid_loss) + 1
        best_valid_acc_val = valid_acc[best_epoch - 1]
        if hasattr(best_valid_acc_val, 'item'):
            best_valid_acc_val = best_valid_acc_val.item()

        fold_results[FOLD] = {
            'best_epoch': best_epoch,
            'best_valid_loss': best_valid_loss,
            'best_valid_acc': best_valid_acc_val,
            'train_acc': train_acc,
            'valid_acc': valid_acc,
            'train_loss': train_loss,
            'valid_loss': valid_loss,
        }

        print(f'\nFold {FOLD} Best -> Epoch: {best_epoch}, '
              f'Valid Loss: {best_valid_loss:.4f}, Valid Acc: {best_valid_acc_val*100:.2f}%')


        # GPU 메모리 정리
        del model, optimizer, train_loader, valid_loader, dataset_train, dataset_valid
        gc.collect()
        torch.cuda.empty_cache()

    print('\n' + '=' * 80)
    print('  5-Fold Cross Validation 완료')
    print('=' * 80)

    print(f'{"Fold":>5} | {"Best Epoch":>10} | {"Valid Loss":>10} | {"Valid Acc":>10}')
    print('-' * 50)

    acc_list = []
    loss_list = []
    for fold in range(NUM_FOLDS):
        r = fold_results[fold]
        print(f'{fold:>5} | {r["best_epoch"]:>10} | {r["best_valid_loss"]:>10.4f} | {r["best_valid_acc"]*100:>9.2f}%')
        acc_list.append(r['best_valid_acc'])
        loss_list.append(r['best_valid_loss'])

    print('-' * 50)
    print(f'{"Mean":>5} | {"":>10} | {np.mean(loss_list):>10.4f} | {np.mean(acc_list)*100:>9.2f}%')
    print(f'{"Std":>5} | {"":>10} | {np.std(loss_list):>10.4f} | {np.std(acc_list)*100:>9.2f}%')

if __name__ == "__main__":
    main()
