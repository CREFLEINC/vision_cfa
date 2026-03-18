import os
import random
import argparse

from torch.utils.data import DataLoader

from cnn.resnet import wide_resnet50_2 as wrn50_2
from cnn.resnet import resnet18 as res18
from cnn.efficientnet import EfficientNet as effnet
from cnn.vgg import vgg19_bn as vgg19

import make_datasets.load_datasets as load_dataset
from make_datasets.load_datasets import LoadDataset

from utils.metric import *
from utils.visualizer import *

from utils.cfa import *
import torch.optim as optim
import warnings

import torch

import json


# config_list는 run()에서 save_path 하위 config.json 기준으로 로드/생성됨
config_list = {}

warnings.filterwarnings("ignore", category=UserWarning)
use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')

def parse_args():
    parser = argparse.ArgumentParser('CFA configuration')
    parser.add_argument('--data_path', type=str, default='/dataset/')
    parser.add_argument('--save_path', type=str, default='/torch/result.line2.0310.ktp.release')
    parser.add_argument('--save_model_type', type=str, choices=['dict', 'total'], default='total')
    parser.add_argument('--load_model_type', type=str, choices=['dict', 'total'], default='total')
    parser.add_argument('--Rd', type=bool, default=False)
    parser.add_argument('--cnn', type=str, choices=['res18', 'wrn50_2', 'effnet-b5', 'vgg19'], default='wrn50_2')
    parser.add_argument('--size', type=int, choices=[224, 256], default=256)
    parser.add_argument('--gamma_c', type=int, default=1)
    parser.add_argument('--gamma_d', type=int, default=1)
    parser.add_argument('--train_batch_size', type=int, default=4)
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--pretrained_path', type=str, default='None')
    parser.add_argument('--pretrained_model_path', type=str, default=None,
                        help='처음에 불러올 백본 모델 경로 (미지정 시 torchvision pretrained 사용)')
    parser.add_argument('--cfa_model_path', type=str, default=None,
                        help='파인튜닝 시 불러올 CFA 모델 경로 (미지정 시 --pretrained_path 또는 새로 초기화)')

    return parser.parse_args()

import torch.onnx

#Function to Convert to ONNX
def Convert_ONNX(model, args):

    # set the model to inference mode
    model.eval()

    # Let's create a dummy input tensor
    dummy_input = torch.randn(1, 1792, 64, 64, dtype=torch.float32)
    dynamic_axes = {'input_0': {0: 'batch_size'},
                    'output_1': {0: 'batch_size'}}
    dummy_input_names = ['input_0']
    output_names = ['output_0', 'output_1']

    cfa_onnx_path = os.path.join(args.save_path, 'cfa.onnx')
    torch.onnx.export(model, dummy_input, cfa_onnx_path,
                      opset_version=12, do_constant_folding=True,
                      input_names=dummy_input_names, output_names=output_names,
                      dynamic_axes=dynamic_axes)
    print(" ")
    print('Model has been converted to ONNX')

def save_checkpoint(model, args):
    print("Saved Model !")
    if args.save_model_type\
            == 'dict':
        state = {'model': model.state_dict()}
        torch.save(state, os.path.join(args.save_path, 'model.pth'))
    elif args.save_model_type == 'total':
        torch.save(model, os.path.join(args.save_path, 'model.pth'))
    Convert_ONNX(model, args)



def _default_config(save_path, cnn):
    return {
        'pretrained_model_path': os.path.join(save_path, cnn + '.onnx'),
        'cfa_model_path': os.path.join(save_path, 'cfa.onnx'),
        'min_s': 0.0,
        'max_s': 1.0,
        'threshold': 0.5,
    }


def run():
    global config_list

    args = parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    config_path = os.path.join(args.save_path, 'config.json')
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            config_list = json.load(f)
    else:
        config_list = _default_config(args.save_path, args.cnn)
        with open(config_path, 'w') as f:
            json.dump(config_list, f, indent=2)
        print('Created %s' % config_path)

    config_list['pretrained_model_path'] = os.path.join(args.save_path, args.cnn + '.onnx')
    config_list['cfa_model_path'] = os.path.join(args.save_path, 'cfa.onnx')

    seed = 1024
    random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    data_path = args.data_path.rstrip('/')
    train_dir = os.path.join(data_path, 'train')
    test_dir = os.path.join(data_path, 'test')
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        raise ValueError(
            'data_path must contain train/ and test/ directly under it. '
            'Given: {}'.format(args.data_path)
        )

    total_roc_auc = []

    # plt.subplots(행 개수, 열 개수, 생성할 그림의 크기)
    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    fig_img_rocauc = ax[0]
    fig_pixel_rocauc = ax[1]

    best_acc = -1
    best_img_roc = -1
    best_pxl_roc = -1
    best_pxl_pro = -1
    run_name = os.path.basename(data_path) or 'dataset'
    print(' ')
    print('%s | newly initialized...' % run_name)

    train_dataset    = LoadDataset(dataset_path  = data_path,
                                    resize        = args.size,
                                    cropsize      = args.size,
                                    info          = 'train')

    test_dataset     = LoadDataset(dataset_path  = data_path,
                                    resize        = args.size,
                                    cropsize      = args.size,
                                    info          = 'test')


    train_loader   = DataLoader(dataset         = train_dataset,
                                batch_size      = args.train_batch_size,
                                pin_memory      =          True,
                                shuffle         =          True,
                                drop_last       =          True,)

    test_loader   =  DataLoader(dataset        =   test_dataset,
                                batch_size     = args.test_batch_size,
                                pin_memory     =           True,
                                drop_last       =          True,)

    load_backbone_from = getattr(args, 'pretrained_model_path', None)
    # .onnx는 추론용이라 백본 로드에 사용 불가 → 무시하고 torchvision pretrained 사용
    if load_backbone_from is not None and load_backbone_from.lower().endswith('.onnx'):
        print('[backbone] .onnx는 학습용 백본 로드에 사용할 수 없습니다. torchvision pretrained 사용.')
        load_backbone_from = None

    if args.cnn == 'wrn50_2':
        model = wrn50_2(pretrained=(load_backbone_from is None), progress=True)
    elif args.cnn == 'res18':
        model = res18(pretrained=(load_backbone_from is None), progress=True)
    elif args.cnn == 'effnet-b5':
        model = effnet.from_pretrained('efficientnet-b5', weights_path=load_backbone_from)
    elif args.cnn == 'vgg19':
        model = vgg19(pretrained=(load_backbone_from is None), progress=True)

    if load_backbone_from is not None and args.cnn != 'effnet-b5':
        if not os.path.isfile(load_backbone_from):
            raise FileNotFoundError(
                '백본 모델 파일을 찾을 수 없습니다: %s (도커에서 해당 경로가 마운트되었는지 확인하세요)' % load_backbone_from
            )
        ckpt = torch.load(load_backbone_from, map_location=device)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'], strict=False)
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=False)
        else:
            model.load_state_dict(ckpt.state_dict(), strict=False)
        print('[backbone] Loaded from %s' % load_backbone_from)

    model = model.to(device)
    model.eval()

    output_onnx = os.path.join(args.save_path, args.cnn + '.onnx')
    input_names = ["input_0"]
    output_names = ["output_0"]
    inputs = torch.randn(1, 3, 256, 256).to(device)
    dynamic_axes = {'input_0': {0: 'batch_size'}}
    torch_out = torch.onnx.export(model, inputs, output_onnx, export_params=True, verbose=False,
                                   input_names=input_names, output_names=output_names,
                                   opset_version=11, dynamic_axes=dynamic_axes)

    load_cfa_from = getattr(args, 'cfa_model_path', None) or (args.pretrained_path if args.pretrained_path and args.pretrained_path != 'None' else None)
    if not load_cfa_from or not load_cfa_from.strip():
        loss_fn = DSVDD(model, train_loader, args.cnn, args.gamma_c, args.gamma_d, device)
        loss_fn = loss_fn.to(device)
    else:
        if args.load_model_type == 'dict':
            pass
            print("[state_dict] Loaded model !")
        elif args.load_model_type == 'total':
            loss_fn = torch.load(load_cfa_from, map_location=torch.device('cpu'))
            loss_fn = loss_fn.to(device)
            print("[whole] Loaded CFA model from %s" % load_cfa_from)

    params = [{'params' : loss_fn.parameters()},]
    optimizer     = optim.AdamW(params        = params,
                                lr            = args.lr,
                                weight_decay  = 5e-4,
                                amsgrad       = True )

    for epoch in tqdm(range(args.epochs), '%s -->'%(run_name)):
        r'TEST PHASE'

        test_imgs = list()
        gt_mask_list = list()
        gt_list = list()
        heatmaps = None

        loss_fn.train()
        for (x, _, _) in train_loader:
            optimizer.zero_grad()
            sample = model(x.to(device))
            train_loss, train_score = loss_fn(sample)
            train_loss.backward()
            optimizer.step()

        loss_fn.eval()

        for x, y, mask in test_loader:
            test_imgs.extend(x.cpu().detach().numpy())
            gt_list.extend(y.cpu().detach().numpy())
            gt_mask_list.extend(mask.cpu().detach().numpy())

            sample = model(x.to(device))

            test_loss, score = loss_fn(sample)

            heatmap = score.cpu().detach()
            heatmap = torch.mean(heatmap, dim=1)
            heatmaps = torch.cat((heatmaps, heatmap), dim=0) if heatmaps != None else heatmap

        heatmaps = upsample(heatmaps, size=x.size(2), mode='bilinear')
        heatmaps = gaussian_smooth(heatmaps, sigma=4)

        gt_mask = np.asarray(gt_mask_list, dtype=object)
        scores = rescale(heatmaps)

        scores = scores

        r'Image-level AUROC'
        fpr, tpr, thresholds, img_roc_auc = cal_img_roc(scores, gt_list)
        optimal_idx = np.argmax(tpr - fpr)
        current_threshold = thresholds[optimal_idx]
        tn, fp, fn, tp, acc, f1, fn_idx, fp_idx = cal_acc(scores, gt_list, current_threshold)

        if img_roc_auc > best_img_roc:
            best_img_roc = img_roc_auc
            best_heatmaps = heatmaps
            best_optimal_threshold = current_threshold
            save_checkpoint(loss_fn, args)
            if acc > best_acc:
                print('best_acc!')
                best_acc = acc
        elif img_roc_auc == best_img_roc:
            if acc > best_acc:
                print('best_acc!')
                best_acc = acc
                best_img_roc = img_roc_auc
                best_heatmaps = heatmaps
                best_optimal_threshold = current_threshold
                save_checkpoint(loss_fn, args)

        print(f'tn: {tn}\n'
              f'fp: {fp}\n'
              f'fn: {fn}\n'
              f'tp: {tp}\n'
              f'f1: {f1}\n'
              f'acc: {acc}\n'
              f'fn_idx: {fn_idx}\n'
              f'fp_idx: {fp_idx}\n')

        fig_img_rocauc.plot(fpr, tpr, label='%s img_ROCAUC: %.3f' % (run_name, img_roc_auc))

        print('[%d / %d]image ROCAUC: %.3f | best: %.3f'% (epoch, args.epochs, img_roc_auc, best_img_roc))

        print('image ROCAUC: %.3f'% (best_img_roc))
        print(f'min: {best_heatmaps.min()}')
        print(f'max: {best_heatmaps.max()}')
        print(f'threshold: {best_optimal_threshold}')
        config_list['min_s'], config_list['max_s'], config_list[
            'threshold'] = float(best_heatmaps.min()), float(best_heatmaps.max()), float(best_optimal_threshold)
        config_path = os.path.join(args.save_path, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config_list, f, indent=2)

    total_roc_auc.append(best_img_roc)

    print('Average ROCAUC: %.3f' % np.mean(total_roc_auc))
    fig_img_rocauc.title.set_text('Average image ROCAUC: %.3f' % np.mean(total_roc_auc))
    fig_img_rocauc.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(args.save_path, 'roc_curve.png'), dpi=100)


if __name__ == '__main__':
    run()
