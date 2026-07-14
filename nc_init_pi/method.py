import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def l2_norm(input):
    input_size = input.size()
    norm = torch.sum(input ** 2, dim=1).add_(1e-12).sqrt()
    output = input / norm.view(-1, 1).expand_as(input)
    return output.view(input_size)


def binarize(labels, nb_classes):
    one_hot = torch.zeros(labels.size(0), nb_classes, device=labels.device)
    return one_hot.scatter_(1, labels.view(-1, 1), 1)


class ProxyAnchorNCPI(nn.Module):
    def __init__(self, nb_classes, sz_embed, mrg=0.1, alpha=32, pi_sigma=0.0):
        super(ProxyAnchorNCPI, self).__init__()
        self.proxies = nn.Parameter(torch.randn(nb_classes, sz_embed).cuda())
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')

        self.nb_classes = nb_classes
        self.sz_embed = sz_embed
        self.mrg = mrg
        self.alpha = alpha
        self.pi_sigma = pi_sigma

    @torch.no_grad()
    def nc_init(self, proxy_vectors):
        if proxy_vectors.size() != self.proxies.size():
            raise ValueError(
                'proxy_vectors must have shape {}, got {}'.format(
                    tuple(self.proxies.size()), tuple(proxy_vectors.size())
                )
            )
        self.proxies.copy_(l2_norm(proxy_vectors.to(self.proxies.device)))

    def forward(self, X, T):
        P = self.proxies
        if self.training and self.pi_sigma > 0:
            P = P + torch.randn_like(P) * self.pi_sigma

        cos = F.linear(l2_norm(X), l2_norm(P))
        P_one_hot = binarize(T, self.nb_classes)
        N_one_hot = 1 - P_one_hot

        pos_exp = torch.exp(-self.alpha * (cos - self.mrg))
        neg_exp = torch.exp(self.alpha * (cos + self.mrg))

        with_pos_proxies = torch.nonzero(P_one_hot.sum(dim=0) != 0).squeeze(dim=1)
        num_valid_proxies = len(with_pos_proxies)

        P_sim_sum = torch.where(P_one_hot == 1, pos_exp, torch.zeros_like(pos_exp)).sum(dim=0)
        N_sim_sum = torch.where(N_one_hot == 1, neg_exp, torch.zeros_like(neg_exp)).sum(dim=0)

        pos_term = torch.log(1 + P_sim_sum).sum() / num_valid_proxies
        neg_term = torch.log(1 + N_sim_sum).sum() / self.nb_classes
        return pos_term + neg_term


def _label_to_proxy_index(dataset):
    labels = sorted(set(dataset.ys))
    return {label: index for index, label in enumerate(labels)}


def _first_principal_component(features):
    class_mean = features.mean(dim=0)
    centered = features - class_mean.view(1, -1)
    if features.size(0) == 1:
        direction = class_mean
    else:
        try:
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            direction = vh[0]
        except AttributeError:
            _, _, v = torch.svd(centered)
            direction = v[:, 0]

    if torch.norm(direction, p=2) < 1e-12:
        direction = class_mean
    elif torch.dot(direction, class_mean) < 0:
        direction = -direction
    return F.normalize(direction, p=2, dim=0)


@torch.no_grad()
def compute_nc_proxy_init(model, dataloader, dataset, nb_classes, device='cuda'):
    was_training = model.training
    model.eval()

    label_to_index = _label_to_proxy_index(dataset)
    class_features = [[] for _ in range(nb_classes)]

    for x, y in tqdm(dataloader, desc='NC-Init feature extraction'):
        x = x.squeeze().to(device)
        embeddings = model(x).detach().cpu()
        labels = y.squeeze().cpu().tolist()
        if not isinstance(labels, list):
            labels = [labels]

        for embedding, label in zip(embeddings, labels):
            class_features[label_to_index[int(label)]].append(embedding)

    proxy_vectors = []
    for class_idx, features in enumerate(class_features):
        if len(features) == 0:
            raise RuntimeError('No features collected for class index {}'.format(class_idx))
        proxy_vectors.append(_first_principal_component(torch.stack(features, dim=0)))

    if was_training:
        model.train()

    return torch.stack(proxy_vectors, dim=0)


@torch.no_grad()
def proxy_drift(proxies, nc_proxy_init):
    proxies = F.normalize(proxies.detach(), p=2, dim=1)
    nc_proxy_init = F.normalize(nc_proxy_init.to(proxies.device), p=2, dim=1)
    return torch.sum((proxies - nc_proxy_init) ** 2, dim=1).mean().item()

