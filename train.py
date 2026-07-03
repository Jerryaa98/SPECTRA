import copy
import math
from sklearn.mixture import GaussianMixture
import torch
import os
import pandas as pd
from loader import ProcessDataset
import os
import random
import numpy as np
import datetime
import pytz
from tqdm import tqdm
import torch
import torch.nn as nn
from loader import FSC89Dataset, FSCILDataset, LBS100Dataset, Ny100Dataset, ProcessDataset
from utils import get_loss, get_parse, get_scores, print_scores, set_seed, setup_logging, get_record
import models
from pengi import pengi
import torch.nn.functional as F
from sklearn.preprocessing import normalize


def log_sinkhorn(cost, reg, num_iters):
    """Entropy-regularized OT in log-space with uniform marginals.

    Args:
        cost: [Q, N] cost matrix (queries x classes).
        reg:  entropy regularization (smaller = sharper assignment).
        num_iters: number of Sinkhorn iterations.
    Returns:
        log_P: [Q, N] log of the transport plan. Self-contained re-implementation
        of the log-domain Sinkhorn used in PT-MAP (bpa/ot.py) so TAPE has no
        cross-repo dependency.
    """
    log_K = -cost / reg
    log_v = torch.zeros(cost.size(1), device=cost.device)
    for _ in range(num_iters):
        log_u = -torch.logsumexp(log_K + log_v[None, :], dim=1)
        log_v = -torch.logsumexp(log_u[:, None] + log_K, dim=0)
    log_P = log_u[:, None] + log_K + log_v[None, :]
    return log_P


class Record(object):
    def __init__(self, args):
        self.args = args
        self.old = []
        self.novel = []
        self.overall = []
    def print(self):
        print(f"*"*20+"Final Results"+"*"*20)
        str_head = "{:<9}".format('Metric')
        str_acc = "{:<9}".format("Acc")
        str_acc_old = "{:<9}".format("Old")
        str_acc_novel = "{:<9}".format("Novel")
        str_f1 = "{:<9}".format("F1")
        str_f1_old = "{:<9}".format("Old")
        str_f1_novel = "{:<9}".format("Novel")
        str_pre = "{:<9}".format("Pre")
        str_pre_old = "{:<9}".format("Old")
        str_pre_novel = "{:<9}".format("Novel")
        str_rec = "{:<9}".format("Rec")
        str_rec_old = "{:<9}".format("Old")
        str_rec_novel = "{:<9}".format("Novel")
        for i in range(self.args.session):
            str_head = str_head + "{:<9}".format('Sess {}'.format(i + 1))
            str_acc = str_acc + "{:<9}".format("{:.1f}".format(self.overall[i][0] *100.0))
            str_acc_old = str_acc_old +  "{:<9}".format("{:.1f}".format(self.old[i][0] *100.0))
            str_acc_novel =str_acc_novel + "{:<9}".format("{:.1f}".format(self.novel[i][0] *100.0))
            str_f1 = str_f1 + "{:<9}".format("{:.1f}".format(self.overall[i][1] *100.0))
            str_f1_old = str_f1_old + "{:<9}".format("{:.1f}".format(self.old[i][1] *100.0))
            str_f1_novel = str_f1_novel + "{:<9}".format("{:.1f}".format(self.novel[i][1] *100.0))
            str_pre = str_pre + "{:<9}".format("{:.1f}".format(self.overall[i][2] *100.0))
            str_pre_old = str_pre_old + "{:<9}".format("{:.1f}".format(self.old[i][2] *100.0))
            str_pre_novel = str_pre_novel + "{:<9}".format("{:.1f}".format(self.novel[i][2] *100.0))
            str_rec = str_rec + "{:<9}".format("{:.1f}".format(self.overall[i][3] *100.0))
            str_rec_old = str_rec_old + "{:<9}".format("{:.1f}".format(self.old[i][3] *100.0))
            str_rec_novel =str_rec_novel + "{:<9}".format("{:.1f}".format(self.novel[i][3] *100.0))
            
        print(str_head)
        print(str_acc)
        print(str_acc_old)
        print(str_acc_novel)
        print(str_f1)
        print(str_f1_old)
        print(str_f1_novel)
        print(str_pre)
        print(str_pre_old)
        print(str_pre_novel)
        print(str_rec)
        print(str_rec_old)
        print(str_rec_novel)

            
            
    def add(self, record):
        self.overall.append(record[0])
        self.novel.append(record[1])
        self.old.append(record[2])
        

    def save(self):
        str_head = "{:<9}".format('Metric')
        str_acc = "{:<9}".format("Acc")
        str_acc_old = "{:<9}".format("Old")
        str_acc_novel = "{:<9}".format("Novel")
        str_f1 = "{:<9}".format("F1")
        str_f1_old = "{:<9}".format("Old")
        str_f1_novel = "{:<9}".format("Novel")
        str_pre = "{:<9}".format("Pre")
        str_pre_old = "{:<9}".format("Old")
        str_pre_novel = "{:<9}".format("Novel")
        str_rec = "{:<9}".format("Rec")
        str_rec_old = "{:<9}".format("Old")
        str_rec_novel = "{:<9}".format("Novel")
        for i in range(self.args.session):
            str_head = str_head + ",{:<9}".format('Sess {}'.format(i + 1))
            str_acc = str_acc + ",{:<9}".format("{:.1f}".format(self.overall[i][0] *100.0))
            str_acc_old = str_acc_old +  ",{:<9}".format("{:.1f}".format(self.old[i][0] *100.0))
            str_acc_novel =str_acc_novel + ",{:<9}".format("{:.1f}".format(self.novel[i][0] *100.0))
            str_f1 = str_f1 + "{:<9}".format(",{:.1f}".format(self.overall[i][1] *100.0))
            str_f1_old = str_f1_old + ",{:<9}".format("{:.1f}".format(self.old[i][1] *100.0))
            str_f1_novel = str_f1_novel + ",{:<9}".format("{:.1f}".format(self.novel[i][1] *100.0))
            str_pre = str_pre + ",{:<9}".format("{:.1f}".format(self.overall[i][2] *100.0))
            str_pre_old = str_pre_old + ",{:<9}".format("{:.1f}".format(self.old[i][2] *100.0))
            str_pre_novel = str_pre_novel + ",{:<9}".format("{:.1f}".format(self.novel[i][2] *100.0))
            str_rec = str_rec + ",{:<9}".format("{:.1f}".format(self.overall[i][3] *100.0))
            str_rec_old = str_rec_old + ",{:<9}".format("{:.1f}".format(self.old[i][3] *100.0))
            str_rec_novel =str_rec_novel + ",{:<9}".format("{:.1f}".format(self.novel[i][3] *100.0))

        csv_file_path = os.path.join(self.args.log_dir, f"{self.args.dataset}_{self.args.seed}.csv")
        with open(csv_file_path, 'a') as csv_f:
           csv_f.write(str_head + "\n")
           csv_f.write(str_acc + "\n")
           csv_f.write(str_acc_old + "\n")
           csv_f.write(str_acc_novel + "\n")
           csv_f.write(str_f1 + "\n")
           csv_f.write(str_f1_old + "\n")
           csv_f.write(str_f1_novel + "\n")
           csv_f.write(str_pre + "\n")
           csv_f.write(str_pre_old + "\n")
           csv_f.write(str_pre_novel + "\n")
           csv_f.write(str_rec + "\n")
           csv_f.write(str_rec_old + "\n")
           csv_f.write(str_rec_novel + "\n")
        csv_f.close()

class Sampler(nn.Module):
    def __init__(self, args):
        super(Sampler, self).__init__()
        self.args = args
        self.dim = args.ctx_dim
        # TOP R
        self.k = 5
        # the number of samples per shot
        self.num_sampled = 20
        self.threshold = 0.8

    def calculate_var(self, features):
        v_mean = features.mean(dim=1) 
        v_cov = []
        for i in range(features.shape[0]):
            diag = torch.var(features[i], dim=0)
            v_cov.append(diag)
        v_cov = torch.stack(v_cov)

        return v_mean, v_cov

    def forward(self, prototypes, queries):
        self.nway = prototypes.shape[0]
        self.kshot = 5
        similarity = prototypes / prototypes.norm(dim=-1, keepdim=True) @ (queries / queries.norm(dim=-1, keepdim=True)).t()
        # (N, K, NQ)
        similarity = -similarity.view(prototypes.shape[0], prototypes.shape[1], -1)

        values, indices = similarity.topk(self.k, dim=2, largest=False, sorted=True)     
        nindices = indices.view(-1, self.k)
       
        convex_feat = []
        for i in range(nindices.shape[0]):
            convex_feat.append(queries.index_select(0, nindices[i]))
        convex_feat = torch.stack(convex_feat) # NK, k, 768

        sampled_data = convex_feat.view(prototypes.shape[0], self.kshot * self.k, self.dim)

        return sampled_data



class ResidualFFNAdapter(nn.Module):
    """Transformer-style FFN adapter applied to the frozen encoder features:

        x' = x + gamma * W2( Dropout( GELU( W1( LayerNorm(x) ) ) ) )

    Pre-LayerNorm + GELU + dropout, with W1: dim->expansion*dim and
    W2: expansion*dim->dim (expansion=4 reproduces a transformer FFN block;
    expansion<1 gives a bottleneck adapter). LayerScale (gamma, learnable,
    small init) keeps the OUTPUT near-identity at the start for stable few-shot
    training while the FFN weights are normally initialised (expressive from
    step 0). Trained jointly with the rest of the classifier via the existing
    classification (+ replay) loss. With no adapter created, behaviour is
    identical to vanilla TAPE."""

    def __init__(self, dim, expansion=4.0, dropout=0.3, layerscale_init=0.1):
        super().__init__()
        hidden = max(1, int(round(dim * expansion)))
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.ones(dim) * layerscale_init)

    def forward(self, x):
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + self.gamma * h


class ProtoPN(torch.nn.Module):
    def __init__(self, args):
        super(ProtoPN, self).__init__()
        self.args = args
        self.way = args.way
        self.session = args.session
        self.dim = args.ctx_dim
        self.classes = range(args.way * args.session)
        self.memory = {cls_name: np.empty((0, self.dim)) for cls_name in self.classes}
        self.old_prototypes = np.zeros((args.way * args.session, args.ctx_dim))
        # 使用嵌入层来表示原型
        ctx_vectors= torch.empty(self.way, self.dim)
        torch.nn.init.normal_(ctx_vectors, std=0.02)

        self.learned_prototypes  = torch.nn.Parameter(ctx_vectors).to(args.device)
        
        self.reference = nn.Linear(self.dim, args.way * args.session, bias=True).to(args.device)
        nn.init.orthogonal_(self.reference.weight)
        nn.init.constant_(self.reference.bias, 0)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
        self.sampler = Sampler(args)

        # Optional trainable residual-FFN adapter on the frozen features
        # (opt-in; --adapter_expansion 0 => disabled => vanilla TAPE).
        self.adapter = None
        exp = getattr(args, 'adapter_expansion', 0.0)
        if exp and exp > 0:
            self.adapter = ResidualFFNAdapter(
                self.dim, expansion=exp,
                dropout=getattr(args, 'adapter_dropout', 0.3),
                layerscale_init=getattr(args, 'adapter_layerscale', 0.1)).to(args.device)
        self.adapter_frozen = False

    def _adapt(self, x):
        """Apply the residual adapter if enabled, else identity. Applied to raw
        features/prototypes/support before normalisation+projection so queries
        and prototypes always live in the same (adapted) space."""
        return self.adapter(x) if self.adapter is not None else x

    def add_memory(self, label, features, session):
        for ul in self.classes:
            # 选择具有相同标签的音频特征
            mask = (label == ul)
            same_label_audio = features[mask]
            # 转换为 NumPy 数组
            same_label_audio_np = same_label_audio.cpu().detach().numpy()    
            self.memory[ul] = np.vstack((self.memory[ul], same_label_audio_np))
            # 更新视觉原型
            if self.memory[ul].shape[0] > 0:
                self.old_prototypes[ul] = self.memory[ul].mean(axis=0)

    

    def Transformation_Matrix(self, prototype, session):
        C = prototype # (N, emd_dim)
        eps = 1e-6 #避免除以0的情况
        R = self.reference.weight[:(session+1) * self.way,:] # (emd_dim, N)

        # 标准化
        power_R = ((R * R).sum(dim=1, keepdim=True)).sqrt()
        R = R / (power_R + eps)

        # 标准化
        power_C = ((C * C).sum(dim=1, keepdim=True)).sqrt()
        C = C / (power_C + eps)
        P = torch.matmul(torch.pinverse(C), R)
        P = P.permute(1, 0)
        return P


    def predict(self, audio_features, session):
        # 获取当前session的原型
        prototypes = torch.tensor(self.old_prototypes[: (1+session) * self.way], dtype=torch.float32).to(self.args.device)
        
        prototypes[session * self.way: (1+session) * self.way] += self.learned_prototypes

        # trainable residual-FFN adapter (no-op if disabled)
        audio_features = self._adapt(audio_features)
        prototypes = self._adapt(prototypes)

        audio_features = F.normalize(audio_features, dim=-1)
        prototypes = F.normalize(prototypes, dim=-1)
        # 投影特征 -- TAPE's closed-form Task-Adapter (skipped with --no_transform)
        if not getattr(self.args, 'no_transform', False):
            P = self.Transformation_Matrix(prototypes, session)
            weight = P.view(P.size(0), P.size(1), 1)
            prototypes = F.conv1d(prototypes.squeeze(0).unsqueeze(2), weight).squeeze(2)
            audio_features = F.conv1d(audio_features.squeeze(0).unsqueeze(2), weight).squeeze(2)
            # 归一化音频特征和原型
            audio_features = F.normalize(audio_features, dim=-1)
            prototypes = F.normalize(prototypes, dim=-1)

        # 计算相似度
        logits = audio_features @ prototypes.t()


        return logits

    def replay_loss(self, session, criterion):
        """Subspace feature replay (anti-forgetting). For every OLD class
        (sessions < current) we sample pseudo embeddings from its stored
        subspace -- the class mean plus Gaussian noise along the top-k singular
        directions of its centred raw support -- and return a cross-entropy
        loss over them. Back-propagated alongside the real loss, it discourages
        the Task-Adapter from distorting old-class separability as new classes
        are added. Only invoked when --subspace_replay is set and session>0."""
        if session <= 0:
            return None
        k = getattr(self.args, 'replay_rank', 3)
        n_per = getattr(self.args, 'replay_per_class', 20)
        feats, labels = [], []
        for c in range(session * self.way):
            mem = self.memory[c]
            if mem.shape[0] < 2:
                continue
            mu = mem.mean(axis=0)
            centered = mem - mu
            try:
                _, S, Vt = np.linalg.svd(centered, full_matrices=False)
            except np.linalg.LinAlgError:
                continue
            if getattr(self.args, 'replay_mode', 'subspace') == 'gaussian':
                # ABLATION: isotropic Gaussian with the SAME total variance as the
                # class cloud, spread over all dims -> destroys the low-rank
                # structure. Tests whether the subspace (low-rank) replay matters.
                total_var = float((S ** 2).sum()) / max(mem.shape[0] - 1, 1)
                sigma = np.sqrt(total_var / centered.shape[1])
                z = np.random.randn(n_per, centered.shape[1]) * sigma
                feats.append(mu[None, :] + z)                 # [n_per, dim]
            else:
                kk = min(k, Vt.shape[0])
                basis = Vt[:kk]                               # [kk, dim]
                std = S[:kk] / np.sqrt(max(mem.shape[0] - 1, 1))  # per-direction std
                z = np.random.randn(n_per, kk) * std[None, :]
                feats.append(mu[None, :] + z @ basis)         # [n_per, dim]
            labels.extend([c] * n_per)
        if not feats:
            return None
        feats_t = torch.tensor(np.concatenate(feats, axis=0),
                               dtype=torch.float32, device=self.args.device)
        labels_t = torch.tensor(labels, dtype=torch.long, device=self.args.device)
        logits = self.predict(feats_t, session)
        return criterion(logits, labels_t)

    def infer(self, audio_features, session):
        # GeoTAPE enhancements are fully opt-in. With the default args
        # (subspace_rank == 0 and ot_em_iters == 0) we fall through to the
        # original TAPE inference below, reproducing vanilla results exactly.
        if getattr(self.args, 'subspace_rank', 0) > 0 or getattr(self.args, 'ot_em_iters', 0) > 0:
            return self._infer_geo(audio_features, session)
        with torch.no_grad():
            prototypes = torch.tensor(self.old_prototypes[: (1+session) * self.way],dtype=torch.float32).to(self.args.device)
            audio_features = self._adapt(audio_features)
            prototypes = self._adapt(prototypes)
            audio_features = F.normalize(audio_features, dim=-1)
            prototypes = F.normalize(prototypes, dim=-1)
            no_tf = getattr(self.args, 'no_transform', False)
            if not no_tf:
                P = self.Transformation_Matrix(prototypes, session)
                weight = P.view(P.size(0), P.size(1), 1)
                prototypes = F.conv1d(prototypes.squeeze(0).unsqueeze(2), weight).squeeze(2)
                audio_features = F.conv1d(audio_features.squeeze(0).unsqueeze(2), weight).squeeze(2)

            samples = []
            # 得到所有的样本，
            for ul in range((session+1)*self.args.way):
                if self.memory[ul].shape[0] > 0:
                    samples.append(self.memory[ul])
            samples_np = np.stack(samples)
            samples_tensor = torch.tensor(samples_np, dtype=torch.float32).to(audio_features.device).view(-1,self.dim)
            samples_tensor = self._adapt(samples_tensor)
            samples_tensor = F.normalize(samples_tensor, dim=-1)
            if not no_tf:
                samples_tensor = F.conv1d(samples_tensor.squeeze(0).unsqueeze(2), weight).squeeze(2).view(prototypes.shape[0],-1, self.dim)
            else:
                samples_tensor = samples_tensor.view(prototypes.shape[0], -1, self.dim)
            # 利用query来计算原型
            sampled_data = self.sampler(samples_tensor, audio_features)
            # import pdb
            # pdb.set_trace()
            c_prototypes = prototypes.view(prototypes.shape[0], -1, self.dim) 
            prototypes = torch.cat((c_prototypes, samples_tensor, sampled_data), dim=1)
            # prototypes = torch.cat((5*c_prototypes, samples_tensor, sampled_data), dim=1)
            prototypes = torch.mean(prototypes, dim=1)

            audio_features = F.normalize(audio_features, dim=-1)
            prototypes = F.normalize(prototypes, dim=-1)
            
            logits = audio_features @ prototypes.t()

        return logits

    # ================================================================
    #  GeoTAPE inference (subspace prototypes + transductive OT-EM)
    #  Only reached when --subspace_rank > 0 or --ot_em_iters > 0.
    # ================================================================
    def _project_inputs(self, audio_features, session):
        """Replicates the projection front-end of infer(): normalize + apply the
        Task-Adapter transformation P to queries and to all stored support
        samples. Returns (queries [Q,dim], support [N,shots,dim]) in the
        projected, per-sample-normalized space."""
        n_cls = (1 + session) * self.way
        prototypes = torch.tensor(self.old_prototypes[:n_cls], dtype=torch.float32).to(self.args.device)
        audio_features = self._adapt(audio_features)
        prototypes = self._adapt(prototypes)
        audio_features = F.normalize(audio_features, dim=-1)
        prototypes = F.normalize(prototypes, dim=-1)
        no_tf = getattr(self.args, 'no_transform', False)
        if not no_tf:
            P = self.Transformation_Matrix(prototypes, session)
            weight = P.view(P.size(0), P.size(1), 1)
            audio_features = F.conv1d(audio_features.squeeze(0).unsqueeze(2), weight).squeeze(2)
            audio_features = F.normalize(audio_features, dim=-1)

        samples = []
        for ul in range(n_cls):
            if self.memory[ul].shape[0] > 0:
                samples.append(self.memory[ul])
        samples_np = np.stack(samples)
        support = torch.tensor(samples_np, dtype=torch.float32).to(audio_features.device).view(-1, self.dim)
        support = self._adapt(support)
        support = F.normalize(support, dim=-1)
        if not no_tf:
            support = F.conv1d(support.squeeze(0).unsqueeze(2), weight).squeeze(2).view(n_cls, -1, self.dim)
        else:
            support = support.view(n_cls, -1, self.dim)
        return audio_features, support

    def _ot_em(self, queries, support, proto):
        """Transductive OT-EM: alternate balanced Sinkhorn soft-assignment of the
        query batch to prototypes (E-step) and a support+query weighted-mean
        prototype update (M-step). Returns refined prototypes [N, dim]."""
        reg = getattr(self.args, 'ot_reg', 0.1)
        sink_iters = getattr(self.args, 'ot_sinkhorn_iters', 20)
        shots = support.shape[1]
        support_sum = support.sum(dim=1)  # [N, dim]
        for _ in range(self.args.ot_em_iters):
            q = F.normalize(queries, dim=-1)
            p = F.normalize(proto, dim=-1)
            cost = 1.0 - q @ p.t()                       # [Q, N]
            log_P = log_sinkhorn(cost, reg, sink_iters)
            R = torch.exp(log_P)                          # [Q, N]
            R = R / (R.sum(dim=1, keepdim=True) + 1e-8)   # per-query responsibilities
            query_sum = R.t() @ queries                   # [N, dim]
            counts = shots + R.sum(dim=0)[:, None]        # [N, 1]
            proto = (support_sum + query_sum) / counts
        return proto

    def _subspace_logits(self, queries, support, proto):
        """Blended distance: alpha * point-to-subspace residual + (1-alpha) *
        centroid cosine distance. The affine subspace for each class is the span
        of the top-k right singular vectors of its support, anchored at proto."""
        k = self.args.subspace_rank
        alpha = getattr(self.args, 'subspace_alpha', 0.5)
        N, S, D = support.shape
        kk = min(k, S - 1, D)
        centered = support - proto[:, None, :]            # [N, S, dim], anchored at proto
        bases = []
        for n in range(N):
            _, _, Vh = torch.linalg.svd(centered[n], full_matrices=False)
            bases.append(Vh[:kk])
        bases = torch.stack(bases)                         # [N, kk, dim]

        # Inter-class subspace orthogonalization across sessions: make each
        # class plane orthogonal to the planes of all previously-learned
        # classes, reducing cross-class interference / forgetting (FFCAC).
        if getattr(self.args, 'orthogonalize_subspace', False):
            bases = self._orthogonalize_bases(bases)

        diff = queries[:, None, :] - proto[None, :, :]     # [Q, N, dim]
        coef = torch.einsum('qnd,nkd->qnk', diff, bases)   # [Q, N, kk]
        proj = torch.einsum('qnk,nkd->qnd', coef, bases)   # [Q, N, dim]
        dist_sub = (diff - proj).norm(dim=-1)              # [Q, N]
        proto_n = F.normalize(proto, dim=-1)
        dist_cos = 1.0 - queries @ proto_n.t()             # [Q, N]
        dist = alpha * dist_sub + (1.0 - alpha) * dist_cos
        return -dist

    def _orthogonalize_bases(self, bases):
        """Sequential cross-class Gram-Schmidt. Classes are indexed in session
        order (class c belongs to session c // way), so iterating low->high
        orthogonalizes each new class's subspace against the accumulated span of
        all earlier (earlier-session and same-session) classes. Directions that
        collapse into the previous span are dropped (zero-padded), so the output
        keeps shape [N, kk, dim] and zero rows contribute nothing to the
        projection. Class means (anchors) are left untouched."""
        N, kk, D = bases.shape
        out = torch.zeros_like(bases)
        Q = bases.new_zeros((0, D))                        # accumulated orthonormal span
        for n in range(N):
            B = bases[n]                                   # [kk, dim], orthonormal (SVD)
            if Q.shape[0] > 0:
                B = B - (B @ Q.t()) @ Q                    # project out earlier classes
            rows = []
            for i in range(B.shape[0]):                    # re-orthonormalize survivors
                v = B[i]
                for u in rows:
                    v = v - (v @ u) * u
                nrm = v.norm()
                if nrm > 1e-6:
                    rows.append(v / nrm)
            if rows:
                R = torch.stack(rows)                      # [r, dim], r <= kk
                out[n, :R.shape[0]] = R
                Q = torch.cat([Q, R], dim=0)
        return out

    def _infer_geo(self, audio_features, session):
        with torch.no_grad():
            queries, support = self._project_inputs(audio_features, session)
            proto = support.mean(dim=1)                     # [N, dim] centroid

            if self.args.ot_em_iters > 0:
                proto = self._ot_em(queries, support, proto)

            if self.args.subspace_rank > 0:
                logits = self._subspace_logits(queries, support, proto)
            else:
                proto = F.normalize(proto, dim=-1)
                logits = queries @ proto.t()
        return logits



def init_epoch(model, dataloader, optimizer, criterion, device, epoch, args, session):

    model['encoder'].eval()
    model['classifier'].eval()
    for batch_idx, (data, label) in enumerate(tqdm(dataloader)):
        data = data.to(device).squeeze(1)
        label = label.to(device)     
        features = model['encoder'](data)
        model['classifier'].add_memory(label, features, session)
    
        

def train_epoch(model, dataloader, optimizer, criterion, device, epoch, args, session):
    """
    在一个训练周期中训练模型。
    
    Args:
        model (dict): 包含模型组件的字典。
        dataloader (torch.utils.data.DataLoader): 包含训练数据的迭代器。
        optimizer (torch.optim.Optimizer): 用于训练模型的优化器。
        criterion (torch.nn.Module): 计算损失函数的模块。
        device (torch.device): 模型和数据所在的设备（CPU或GPU）。
        epoch (int): 当前训练周期数。
        args (object): 参数对象。
        session (int): 当前会话编号。
    
    Returns:
        tuple: 包含平均损失、实际标签和预测标签的元组。
            - avg_loss (float): 平均损失。
            - actual_labels (list): 实际标签列表。
            - predicted_labels (list): 预测标签列表。
    """
    # model['encoder'].train()
    model['classifier'].train()
    losses = []
    actual_labels = []
    predicted_labels = []
    for batch_idx, (data, label) in enumerate(tqdm(dataloader)):
        data = data.to(device).squeeze(1)
        label = label.to(device)     
        features = model['encoder'](data)
        logits = model['classifier'].predict(features, session)
        loss = criterion(logits, label)
        # Anti-forgetting: replay pseudo old-class features (opt-in, gated).
        if getattr(args, 'subspace_replay', False) and session > 0:
            rloss = model['classifier'].replay_loss(session, criterion)
            if rloss is not None:
                loss = loss + getattr(args, 'replay_weight', 1.0) * rloss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        actual_labels.extend(label.cpu().numpy())
        predicted_labels.extend(torch.argmax(logits, dim=1).cpu().numpy())

    avg_loss = sum(losses) / len(losses)
    return avg_loss, actual_labels, predicted_labels


def train_session(model, data, optimizer, criterion, device, epoch, args, session):
    """
    训练一个会话的数据。
    
    Args:
        model (dict): 包含模型组件的字典。
        data (object): 数据对象。
        optimizer (torch.optim.Optimizer): 用于训练模型的优化器。
        criterion (torch.nn.Module): 计算损失函数的模块。
        device (torch.device): 模型和数据所在的设备（CPU或GPU）。
        epoch (int): 总训练周期数。
        args (object): 参数对象。
        session (int): 当前会话编号。
    """
    # Optionally freeze the adapter after a given session (anti-forgetting:
    # learn the representation early, then keep it fixed). -1 = never freeze.
    clf = model['classifier']
    fa = getattr(args, 'adapter_freeze_after', -1)
    if clf.adapter is not None and fa >= 0 and session > fa and not clf.adapter_frozen:
        for p in clf.adapter.parameters():
            p.requires_grad = False
        clf.adapter_frozen = True
        print(f"[adapter] frozen starting at session {session}")

    train_data = data.train_sessions[session]
    train_data.reset_index(drop=True)
    train_dataset = ProcessDataset(train_data, data.label_mapping)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers)
    
    # 初始化一个原型
    init_epoch(model, train_dataloader, optimizer, criterion, device, epoch, args, session)
    print(f"\n\n-------------------------------\nInit (Session {session})\n-------------------------------\n")
    for ep in range(epoch):
        train_loss, actual_labels, predicted_labels = train_epoch(model, train_dataloader, optimizer, criterion, device, ep, args, session)
        accuracy, f1_score, precision, recall = get_scores(actual_labels, predicted_labels, args.classes[:(session+1)* args.way])
        print(f"\n\n-------------------------------\nTrain (Epoch {epoch}/{ep+1})\n-------------------------------\n")
        print_scores(accuracy, f1_score, precision, recall, train_loss) 

def test_session(model, data, optimizer, criterion, device, epoch, args, session):
    """
    测试一个会话的数据。
    
    Args:
        model (dict): 包含模型组件的字典。
        data (object): 数据对象。
        optimizer (torch.optim.Optimizer): 用于训练模型的优化器。
        criterion (torch.nn.Module): 计算损失函数的模块。
        device (torch.device): 模型和数据所在的设备（CPU或GPU）。
        epoch (int): 总训练周期数。
        args (object): 参数对象。
        session (int): 当前会话编号。
    """
    if session == 0:
        test_data = data.test_sessions[session]
    else:
        test_data = pd.concat(data.test_sessions[:session+1])
        test_data.reset_index(drop=True)
    test_dataset = ProcessDataset(test_data, data.label_mapping)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=True, num_workers=args.num_workers)
    with torch.no_grad():
        model['encoder'].eval()
        model['classifier'].eval()
        losses = []
        actual_labels = []
        predicted_labels = []
        for batch_idx, (data, label) in enumerate(tqdm(test_dataloader)):
            data = data.to(device).squeeze(1)
            label = label.to(device)     
            features = model['encoder'](data)
            logits = model['classifier'].infer(features, session)
            loss = criterion(logits, label)
            losses.append(loss.item())
            actual_labels.extend(label.cpu().numpy())
            predicted_labels.extend(torch.argmax(logits, dim=1).cpu().numpy())

    avg_loss = sum(losses) / len(losses)
    return avg_loss, actual_labels, predicted_labels


def dump_embeddings_npy(model, data, device, args, session):
    """Save per-session test embeddings for t-SNE: the raw frozen encoder
    features ('classical') and SPECTRA's calibrated+projected features, plus
    labels. Gated by --dump_embeddings (a directory). No effect otherwise."""
    out = args.dump_embeddings
    os.makedirs(out, exist_ok=True)
    if session == 0:
        test_data = data.test_sessions[session]
    else:
        test_data = pd.concat(data.test_sessions[:session + 1])
        test_data.reset_index(drop=True)
    dl = torch.utils.data.DataLoader(ProcessDataset(test_data, data.label_mapping),
                                     batch_size=args.test_batch_size, shuffle=False,
                                     num_workers=args.num_workers)
    frozen, spectra, labels = [], [], []
    with torch.no_grad():
        model['encoder'].eval(); model['classifier'].eval()
        for d, label in dl:
            d = d.to(device).squeeze(1)
            feats = model['encoder'](d)                                   # frozen [B,dim]
            q, _ = model['classifier']._project_inputs(feats, session)    # calibrated+projected
            frozen.append(feats.cpu().numpy())
            spectra.append(q.cpu().numpy())
            labels.append(label.cpu().numpy())
        # class prototypes in both spaces (baseline = raw mean; SPECTRA = projected)
        clf = model['classifier']
        n_cls = (1 + session) * clf.way
        proto = torch.tensor(clf.old_prototypes[:n_cls], dtype=torch.float32, device=device)
        proto_frozen = proto.cpu().numpy()
        pa = F.normalize(clf._adapt(proto), dim=-1)
        if not getattr(args, 'no_transform', False):
            P = clf.Transformation_Matrix(pa, session)
            w = P.view(P.size(0), P.size(1), 1)
            pa = F.normalize(F.conv1d(pa.squeeze(0).unsqueeze(2), w).squeeze(2), dim=-1)
        proto_spectra = pa.cpu().numpy()
    np.save(os.path.join(out, f"sess{session}_frozen.npy"), np.concatenate(frozen))
    np.save(os.path.join(out, f"sess{session}_spectra.npy"), np.concatenate(spectra))
    np.save(os.path.join(out, f"sess{session}_labels.npy"), np.concatenate(labels))
    np.save(os.path.join(out, f"sess{session}_frozen_proto.npy"), proto_frozen)
    np.save(os.path.join(out, f"sess{session}_spectra_proto.npy"), proto_spectra)
    np.save(os.path.join(out, f"sess{session}_proto_labels.npy"), np.arange(n_cls))
    print(f"[dump] session {session}: saved {sum(len(l) for l in labels)} embeddings "
          f"+ {n_cls} prototypes to {out}")


def train(model, data, optimizer, criterion, device, epoch, args):
    """
    训练整个模型。
    
    Args:
        model (dict): 包含模型组件的字典。
        data (object): 数据对象。
        optimizer (torch.optim.Optimizer): 用于训练模型的优化器。
        criterion (torch.nn.Module): 计算损失函数的模块。
        device (torch.device): 模型和数据所在的设备（CPU或GPU）。
        epoch (int): 总训练周期数。
        args (object): 参数对象。
    """
    record = Record(args)
    for session in range(args.session):
        print("*"*20 + "Session {}".format(session + 1) + "*"*20)
        train_session(model, data, optimizer, criterion, device, epoch, args, session)
        # 使用训练好的原型更新原型
        model['classifier'].old_prototypes[session*args.way:(session+1)*args.way] = model['classifier'].learned_prototypes.detach().cpu().numpy() + model['classifier'].old_prototypes[session*args.way:(session+1)*args.way]
        test_loss, actual_labels, predicted_labels = test_session(model, data, optimizer, criterion, device, epoch, args, session)
        accuracy, f1_score, precision, recall = get_scores(actual_labels, predicted_labels, args.classes[:(session+1)* args.way])
        print(f"\n\n-------------------------------\nTest (Session {session})\n-------------------------------\n")
        print_scores(accuracy, f1_score, precision, recall, test_loss) 
        record.add(get_record(actual_labels, predicted_labels, session, args))
        if getattr(args, 'dump_embeddings', ''):
            dump_embeddings_npy(model, data, device, args, session)
        # model['classifier'].soft_calibration(args, session)
    record.print()
    record.save()

if __name__ == '__main__':
    date_now = datetime.datetime.now(pytz.timezone('Asia/Shanghai'))
    print(f'Time & Date = {date_now.strftime("%I:%M %p")}, {date_now.strftime("%d_%b_%Y")} \n')
    print(f"{'*'*20} Begin experiment {'*'*20}")
    
    args = get_parse()
    
    if args.cuda != -1:
        args.device = torch.device(f'cuda:{args.cuda}')
    else:
        args.device = torch.device('cpu')
    set_seed(args.seed)
    log_file = setup_logging(args)
    
    # 加载数据集
    print(f'Time & Date = {date_now.strftime("%I:%M %p")}, {date_now.strftime("%d_%b_%Y")} \n')
    print(f"{'*'*20} Create Dataset {'*'*20}")
    
    if args.dataset == 'FSC':
        dataset = FSC89Dataset()
    elif args.dataset == 'LBS':
        dataset = LBS100Dataset()
    elif args.dataset == 'Ny':
        dataset = Ny100Dataset()
    data = FSCILDataset(args, dataset)
    args.classnames = data.selected_classnames
    args.classes = data.classes

    # 加载模型
    print(f'Time & Date = {date_now.strftime("%I:%M %p")}, {date_now.strftime("%d_%b_%Y")} \n')
    print(f"{'*'*20} Create Model {'*'*20}")

    model = {}
    model['encoder'] = models.Encoder(args, pengi).to(args.device)
    model['classifier'] = ProtoPN(args)

    # 设置优化器
    optimizer = torch.optim.Adam([
        {'params': model['classifier'].parameters()}
    ], lr=args.lr)

    # 开始训练
    train(model, data, optimizer, get_loss(args), args.device, args.n_epochs, args)
