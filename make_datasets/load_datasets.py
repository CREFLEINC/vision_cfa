import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
import cv2
import random


import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2


def random_zoom_shift(image, zoom_range=(0.9, 1.1), shift_range=(-20, 20)):
    # 랜덤하게 확대/축소
    zoom_factor = np.random.uniform(*zoom_range)
    new_height, new_width = int(image.shape[0] * zoom_factor), int(image.shape[1] * zoom_factor)
    image = cv2.resize(image, (new_width, new_height))

    # 랜덤하게 이동
    shift_x = np.random.randint(*shift_range)
    shift_y = np.random.randint(*shift_range)
    M = np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32)
    image = cv2.warpAffine(image, M, (new_width, new_height))

    return image


class LoadDataset(Dataset):
    """dataset_path 직하위에 train/, test/가 있는 경로를 받습니다.
    구조: dataset_path/train/{good,bad}/, dataset_path/test/{good,bad}/, dataset_path/ground_truth/
    """
    def __init__(self, dataset_path, resize=256, cropsize=256, info='train', train=True, **kwargs):
        # 하위 호환: class_name 인자 무시
        if not os.path.isdir(dataset_path):
            raise ValueError('dataset_path does not exist: {}'.format(dataset_path))
        phase_dir = os.path.join(dataset_path, info)
        if not os.path.isdir(phase_dir):
            raise ValueError(
                'Phase "{}" not found under dataset_path. Expected: {}'.format(info, phase_dir)
            )
        self.dataset_path = dataset_path
        self.resize = resize
        self.cropsize = cropsize
        self.info = info

        self.x, self.y, self.mask = self.load_dataset_folder()

        if train==True:
            # 0.6, 0.7, 0.8 또는 0.9 중에서 랜덤하게 선택
            brightness_factor_1 = round(random.choice([0.7, 0.8, 0.9, 1.0]), 1)

            # 0.6, 0.7, 0.8 또는 0.9 중에서 랜덤하게 선택
            brightness_factor_2 = round(random.choice([1.1, 1.2, 1.3, 1.4, 1.5, 1.6]), 1)

            self.transform_x = T.Compose([T.Resize((self.resize, self.resize), Image.Resampling.LANCZOS),
                                          T.RandomHorizontalFlip(), 
                                          T.RandomVerticalFlip(),
                                          T.ToTensor(),
                                          T.Normalize(mean=[0.485, 0.456, 0.406],
                                                      std=[0.229, 0.224, 0.225])])

            self.transform_mask = T.Compose([T.Resize((self.resize, self.resize), Image.NEAREST),
                                             T.ToTensor()])

        else:
            self.transform_x = T.Compose([T.Resize((self.resize, self.resize), Image.ANTIALIAS),
                                          T.RandomHorizontalFlip(),
                                          T.RandomVerticalFlip(),
                                          T.ToTensor(),
                                          T.Normalize(mean=[0.485, 0.456, 0.406],
                                                      std=[0.229, 0.224, 0.225])])

            self.transform_mask = T.Compose([T.Resize((self.resize, self.resize), Image.NEAREST),

                                             T.ToTensor()])

    def __getitem__(self, idx):
        x, y, mask = self.x[idx], self.y[idx], self.mask[idx]
        x = Image.open(x).convert('RGB')
        x = self.transform_x(x)

        # 마스크가 없거나 경로가 존재하지 않으면, 픽셀 단위 평가는 건너뛰기 위해
        # 0으로 채워진 더미 마스크를 사용한다.
        if (
            y == 0
            or mask is None
            or (isinstance(mask, str) and not os.path.isfile(mask))
        ):
            mask = torch.zeros([1, self.cropsize, self.cropsize])
        else:
            mask = Image.open(mask)
            mask = self.transform_mask(mask)

        return x, y, mask

    def __len__(self):
        return len(self.x)

    def load_dataset_folder(self):
        phase = self.info
        x, y, mask = [], [], []

        img_dir = os.path.join(self.dataset_path, phase)
        gt_dir = os.path.join(self.dataset_path, 'ground_truth')

        img_types = [f for f in sorted(os.listdir(img_dir)) if not f.startswith('.DS_Store')]
        # img_types = sorted(os.listdir(img_dir))
        print(img_types)
        for img_type in img_types:

            img_type_dir = os.path.join(img_dir, img_type)
            print(img_type_dir)
            if not os.path.isdir(img_type_dir):
                continue
            img_fpath_list = sorted([os.path.join(img_type_dir, f)
                                     for f in os.listdir(img_type_dir)
                                     if f.endswith('.bmp')])
            if phase == 'train':
                img_fpath_list = img_fpath_list
            x.extend(img_fpath_list)

            print(phase)

            if phase == 'real_test':
                y.extend([0] * len(img_fpath_list))
                mask.extend([None] * len(img_fpath_list))
            else:
                if img_type == 'good':
                    y.extend([0] * len(img_fpath_list))
                    mask.extend([None] * len(img_fpath_list))
                else:
                    # anomaly (bad) 이미지. ground_truth 마스크가 없으면 None으로 채워서
                    # 픽셀 단위 평가는 건너뛰고 이미지 단위 평가만 수행한다.
                    y.extend([1] * len(img_fpath_list))
                    gt_type_dir = os.path.join(gt_dir, img_type)
                    if not os.path.isdir(gt_type_dir):
                        mask.extend([None] * len(img_fpath_list))
                    else:
                        img_fname_list = [os.path.splitext(os.path.basename(f))[0] for f in img_fpath_list]
                        gt_fpath_list = [os.path.join(gt_type_dir, img_fname + '_mask.png')
                                         for img_fname in img_fname_list]
                        mask.extend(gt_fpath_list)
        y = list(map(int, y))

        assert len(x) == len(y), 'number of x and y should be same'

        return list(x), list(y), list(mask)
