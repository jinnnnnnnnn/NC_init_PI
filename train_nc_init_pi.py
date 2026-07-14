import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from nc_init_pi.method import ProxyAnchorNCPI, compute_nc_proxy_init, proxy_drift


def parse_args():
    parser = argparse.ArgumentParser(
        description='NC-Init with Perturbation Injection on top of Proxy Anchor.'
    )
    parser.add_argument('--proxy-anchor-dir', default='./Proxy-Anchor-CVPR2020',
        help='Path to the unmodified Proxy-Anchor-CVPR2020 repository.')
    parser.add_argument('--data-root', default='./data',
        help='Dataset root containing CUB_200_2011, cars196, Stanford_Online_Products, or Inshop_Clothes.')
    parser.add_argument('--LOG_DIR', default='./logs', help='Path to log folder')
    parser.add_argument('--dataset', default='cub', help='cub, cars, SOP, or Inshop')
    parser.add_argument('--embedding-size', default=512, type=int, dest='sz_embedding')
    parser.add_argument('--batch-size', default=150, type=int, dest='sz_batch')
    parser.add_argument('--epochs', default=60, type=int, dest='nb_epochs')
    parser.add_argument('--gpu-id', default=0, type=int)
    parser.add_argument('--workers', default=4, type=int, dest='nb_workers')
    parser.add_argument('--model', default='bn_inception')
    parser.add_argument('--optimizer', default='adamw')
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight-decay', default=1e-4, type=float)
    parser.add_argument('--lr-decay-step', default=10, type=int)
    parser.add_argument('--lr-decay-gamma', default=0.5, type=float)
    parser.add_argument('--alpha', default=32, type=float)
    parser.add_argument('--mrg', default=0.1, type=float)
    parser.add_argument('--IPC', type=int)
    parser.add_argument('--warm', default=1, type=int)
    parser.add_argument('--warm-lr', default=None, type=float,
        help='Warmup LR for embedding/proxies. Paper: CUB 0.001, Cars/SOP/Inshop 0.005.')
    parser.add_argument('--bn-freeze', default=1, type=int)
    parser.add_argument('--l2-norm', default=1, type=int)
    parser.add_argument('--remark', default='')
    parser.add_argument('--nc-init', default=1, type=int,
        help='Initialize proxies with class-wise PCA directions.')
    parser.add_argument('--pi-sigma', default=0.0, type=float,
        help='Proxy perturbation stddev. Paper: CUB 0.01, Cars/SOP 0.0001, Inshop 0.001.')
    return parser.parse_args()


def import_proxy_anchor(proxy_anchor_dir):
    code_dir = os.path.abspath(os.path.join(proxy_anchor_dir, 'code'))
    if not os.path.isdir(code_dir):
        raise RuntimeError('Proxy Anchor code directory not found: {}'.format(code_dir))
    sys.path.insert(0, code_dir)

    import dataset
    import utils
    from dataset import sampler
    from dataset.Inshop import Inshop_Dataset
    from net.bn_inception import bn_inception
    from net.googlenet import googlenet
    from net.resnet import Resnet18, Resnet50, Resnet101
    return dataset, utils, sampler, Inshop_Dataset, bn_inception, googlenet, Resnet18, Resnet50, Resnet101


def seed_everything(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(args, dataset_mod, sampler_mod, Inshop_Dataset):
    data_root = os.path.abspath(args.data_root)
    transform_train = dataset_mod.utils.make_transform(
        is_train=True,
        is_inception=(args.model == 'bn_inception')
    )
    transform_eval = dataset_mod.utils.make_transform(
        is_train=False,
        is_inception=(args.model == 'bn_inception')
    )

    if args.dataset != 'Inshop':
        trn_dataset = dataset_mod.load(args.dataset, data_root, 'train', transform_train)
    else:
        trn_dataset = Inshop_Dataset(data_root, 'train', transform_train)

    if args.IPC:
        balanced_sampler = sampler_mod.BalancedSampler(
            trn_dataset,
            batch_size=args.sz_batch,
            images_per_class=args.IPC
        )
        batch_sampler = torch.utils.data.sampler.BatchSampler(
            balanced_sampler,
            batch_size=args.sz_batch,
            drop_last=True
        )
        dl_tr = torch.utils.data.DataLoader(
            trn_dataset,
            num_workers=args.nb_workers,
            pin_memory=True,
            batch_sampler=batch_sampler
        )
        print('Balanced Sampling')
    else:
        dl_tr = torch.utils.data.DataLoader(
            trn_dataset,
            batch_size=args.sz_batch,
            shuffle=True,
            num_workers=args.nb_workers,
            drop_last=True,
            pin_memory=True
        )
        print('Random Sampling')

    if args.dataset != 'Inshop':
        ev_dataset = dataset_mod.load(args.dataset, data_root, 'eval', transform_eval)
        dl_ev = torch.utils.data.DataLoader(
            ev_dataset,
            batch_size=args.sz_batch,
            shuffle=False,
            num_workers=args.nb_workers,
            pin_memory=True
        )
        return trn_dataset, dl_tr, dl_ev, None, None

    query_dataset = Inshop_Dataset(data_root, 'query', transform_eval)
    gallery_dataset = Inshop_Dataset(data_root, 'gallery', transform_eval)
    dl_query = torch.utils.data.DataLoader(
        query_dataset,
        batch_size=args.sz_batch,
        shuffle=False,
        num_workers=args.nb_workers,
        pin_memory=True
    )
    dl_gallery = torch.utils.data.DataLoader(
        gallery_dataset,
        batch_size=args.sz_batch,
        shuffle=False,
        num_workers=args.nb_workers,
        pin_memory=True
    )
    return trn_dataset, dl_tr, None, dl_query, dl_gallery


def build_model(args, bn_inception, googlenet, Resnet18, Resnet50, Resnet101):
    if args.model.find('googlenet') + 1:
        model = googlenet(args.sz_embedding, pretrained=True, is_norm=args.l2_norm, bn_freeze=args.bn_freeze)
    elif args.model.find('bn_inception') + 1:
        model = bn_inception(args.sz_embedding, pretrained=True, is_norm=args.l2_norm, bn_freeze=args.bn_freeze)
    elif args.model.find('resnet18') + 1:
        model = Resnet18(args.sz_embedding, pretrained=True, is_norm=args.l2_norm, bn_freeze=args.bn_freeze)
    elif args.model.find('resnet50') + 1:
        model = Resnet50(args.sz_embedding, pretrained=True, is_norm=args.l2_norm, bn_freeze=args.bn_freeze)
    elif args.model.find('resnet101') + 1:
        model = Resnet101(args.sz_embedding, pretrained=True, is_norm=args.l2_norm, bn_freeze=args.bn_freeze)
    else:
        raise ValueError('Unknown model: {}'.format(args.model))
    return model.cuda()


def build_optimizer(args, model, criterion):
    embedding_params = model.model.embedding.parameters() if args.gpu_id != -1 else model.module.model.embedding.parameters()
    all_model_params = model.parameters() if args.gpu_id != -1 else model.module.parameters()
    backbone_params = list(set(all_model_params).difference(set(embedding_params)))

    param_groups = [
        {'params': backbone_params, 'name': 'backbone'},
        {'params': model.model.embedding.parameters() if args.gpu_id != -1 else model.module.model.embedding.parameters(),
         'lr': args.lr, 'name': 'embedding'},
        {'params': criterion.parameters(), 'lr': args.lr * 100, 'name': 'proxies'},
    ]

    if args.optimizer == 'sgd':
        return torch.optim.SGD(param_groups, lr=args.lr, weight_decay=args.weight_decay, momentum=0.9, nesterov=True)
    if args.optimizer == 'adam':
        return torch.optim.Adam(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == 'rmsprop':
        return torch.optim.RMSprop(param_groups, lr=args.lr, alpha=0.9, weight_decay=args.weight_decay, momentum=0.9)
    if args.optimizer == 'adamw':
        return torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    raise ValueError('Unknown optimizer: {}'.format(args.optimizer))


def set_warmup_lr(opt, warm_lr):
    for group in opt.param_groups:
        if group.get('name') in ['embedding', 'proxies']:
            group['lr'] = warm_lr


def restore_base_lr(opt, args):
    opt.param_groups[0]['lr'] = args.lr
    opt.param_groups[1]['lr'] = args.lr
    opt.param_groups[2]['lr'] = args.lr * 100


def evaluate(args, utils_mod, model, dl_ev, dl_query, dl_gallery):
    if args.dataset == 'Inshop':
        return utils_mod.evaluate_cos_Inshop(model, dl_query, dl_gallery)
    if args.dataset != 'SOP':
        return utils_mod.evaluate_cos(model, dl_ev)
    return utils_mod.evaluate_cos_SOP(model, dl_ev)


def main():
    args = parse_args()
    seed_everything()
    if args.gpu_id != -1:
        torch.cuda.set_device(args.gpu_id)

    dataset_mod, utils_mod, sampler_mod, Inshop_Dataset, bn_inception, googlenet, Resnet18, Resnet50, Resnet101 = import_proxy_anchor(args.proxy_anchor_dir)

    trn_dataset, dl_tr, dl_ev, dl_query, dl_gallery = build_dataloaders(
        args, dataset_mod, sampler_mod, Inshop_Dataset
    )
    nb_classes = trn_dataset.nb_classes()

    model = build_model(args, bn_inception, googlenet, Resnet18, Resnet50, Resnet101)
    if args.gpu_id == -1:
        model = nn.DataParallel(model)

    criterion = ProxyAnchorNCPI(
        nb_classes=nb_classes,
        sz_embed=args.sz_embedding,
        mrg=args.mrg,
        alpha=args.alpha,
        pi_sigma=args.pi_sigma
    ).cuda()

    opt = build_optimizer(args, model, criterion)
    scheduler = torch.optim.lr_scheduler.StepLR(
        opt,
        step_size=args.lr_decay_step,
        gamma=args.lr_decay_gamma
    )

    nc_proxy_init = None
    if args.nc_init:
        nc_loader = torch.utils.data.DataLoader(
            trn_dataset,
            batch_size=args.sz_batch,
            shuffle=False,
            num_workers=args.nb_workers,
            pin_memory=True
        )
        nc_proxy_init = compute_nc_proxy_init(
            model=model,
            dataloader=nc_loader,
            dataset=trn_dataset,
            nb_classes=nb_classes,
            device='cuda'
        )
        criterion.nc_init(nc_proxy_init)
        print('Applied NC-Init to Proxy Anchor proxies.')

    try:
        import wandb
        use_wandb = True
    except ImportError:
        wandb = None
        use_wandb = False

    log_dir = os.path.join(
        args.LOG_DIR,
        'logs_{}/{}_NCInitPI_embedding{}_alpha{}_mrg{}_{}_lr{}_batch{}{}'.format(
            args.dataset, args.model, args.sz_embedding, args.alpha,
            args.mrg, args.optimizer, args.lr, args.sz_batch, args.remark
        )
    )
    if use_wandb:
        wandb.init(project=args.dataset + '_NCInitPI', notes=log_dir)
        wandb.config.update(args)

    print('Training parameters: {}'.format(vars(args)))
    print('Training for {} epochs.'.format(args.nb_epochs))

    best_recall = [0]
    best_epoch = 0

    for epoch in range(args.nb_epochs):
        model.train()
        if args.bn_freeze:
            modules = model.model.modules() if args.gpu_id != -1 else model.module.model.modules()
            for module in modules:
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

        if args.warm > 0:
            if args.gpu_id != -1:
                trainable_params = list(model.model.embedding.parameters()) + list(criterion.parameters())
            else:
                trainable_params = list(model.module.model.embedding.parameters()) + list(criterion.parameters())

            if epoch == 0:
                for param in list(set(model.parameters()).difference(set(trainable_params))):
                    param.requires_grad = False
                if args.warm_lr is not None:
                    set_warmup_lr(opt, args.warm_lr)
            if epoch == args.warm:
                for param in list(set(model.parameters()).difference(set(trainable_params))):
                    param.requires_grad = True
                if args.warm_lr is not None:
                    restore_base_lr(opt, args)

        losses_per_epoch = []
        pbar = tqdm(enumerate(dl_tr), total=len(dl_tr))
        for batch_idx, (x, y) in pbar:
            m = model(x.squeeze().cuda())
            loss = criterion(m, y.squeeze().cuda())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 10)
            torch.nn.utils.clip_grad_value_(criterion.parameters(), 10)

            losses_per_epoch.append(loss.data.cpu().numpy())
            opt.step()

            pbar.set_description(
                'Train Epoch: {} [{}/{} ({:.0f}%)] Loss: {:.6f}'.format(
                    epoch, batch_idx + 1, len(dl_tr),
                    100. * batch_idx / len(dl_tr),
                    loss.item()
                )
            )

        mean_loss = np.mean(losses_per_epoch)
        if use_wandb:
            wandb.log({'loss': mean_loss}, step=epoch)
        if nc_proxy_init is not None:
            drift = proxy_drift(criterion.proxies, nc_proxy_init)
            print('Proxy drift from NC-Init: {:.6f}'.format(drift))
            if use_wandb:
                wandb.log({'proxy_drift': drift}, step=epoch)
        scheduler.step()

        with torch.no_grad():
            print('**Evaluating...**')
            recalls = evaluate(args, utils_mod, model, dl_ev, dl_query, dl_gallery)

        if use_wandb:
            if args.dataset == 'Inshop':
                for i, k in enumerate([1, 10, 20, 30, 40, 50]):
                    wandb.log({'R@{}'.format(k): recalls[i]}, step=epoch)
            elif args.dataset != 'SOP':
                for i in range(6):
                    wandb.log({'R@{}'.format(2 ** i): recalls[i]}, step=epoch)
            else:
                for i in range(4):
                    wandb.log({'R@{}'.format(10 ** i): recalls[i]}, step=epoch)

        if best_recall[0] < recalls[0]:
            best_recall = recalls
            best_epoch = epoch
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            torch.save({'model_state_dict': model.state_dict()}, '{}/{}_{}_best.pth'.format(log_dir, args.dataset, args.model))
            with open('{}/{}_{}_best_results.txt'.format(log_dir, args.dataset, args.model), 'w') as f:
                f.write('Best Epoch: {}\n'.format(best_epoch))
                if args.dataset == 'Inshop':
                    for i, k in enumerate([1, 10, 20, 30, 40, 50]):
                        f.write('Best Recall@{}: {:.4f}\n'.format(k, best_recall[i] * 100))
                elif args.dataset != 'SOP':
                    for i in range(6):
                        f.write('Best Recall@{}: {:.4f}\n'.format(2 ** i, best_recall[i] * 100))
                else:
                    for i in range(4):
                        f.write('Best Recall@{}: {:.4f}\n'.format(10 ** i, best_recall[i] * 100))


if __name__ == '__main__':
    main()
