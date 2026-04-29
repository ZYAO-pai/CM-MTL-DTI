# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


#
# class NNConvNet(nn.Module):
#     def __init__(self, node_feature_dim, edge_feature_dim, edge_hidden_dim, latent_dim):
#         super(NNConvNet, self).__init__()
#         # 第一层
#         # edge_network1 = nn.Sequential(
#         #     nn.Linear(edge_feature_dim, edge_hidden_dim),
#         #     nn.ReLU(),
#         #     nn.Linear(edge_hidden_dim, node_feature_dim * node_feature_dim)
#         # )
#         self.gru1 = GRUAggregation(node_feature_dim, node_feature_dim)
#         self.gru2 = GRUAggregation(node_feature_dim, node_feature_dim)
#         # self.gru2 = SetTransformerAggregation(node_feature_dim)
#
#         # self.nnconv1 = NNConv(node_feature_dim, node_feature_dim, edge_network1, aggr="mean")
#         self.nnconv1 = PDNConv(node_feature_dim, node_feature_dim, edge_feature_dim, edge_hidden_dim, aggr='mean')
#         self.nnconv2 = PDNConv(node_feature_dim, node_feature_dim, edge_feature_dim, edge_hidden_dim, aggr='mean')
#         # # 第二层
#         # edge_network2 = nn.Sequential(
#         #     nn.Linear(edge_feature_dim, edge_hidden_dim),
#         #     nn.ReLU(),
#         #     nn.Linear(edge_hidden_dim, 32 * 16)
#         # )
#         # self.nnconv2 = NNConv(32, 16, edge_network2, aggr="mean")
#
#         self.dropout = nn.Dropout(0.2)
#         self.relu = nn.ReLU()
#         self.set2set = Set2Set(24, processing_steps=3)
#         self.fc2 = nn.Linear(node_feature_dim, latent_dim)
#         # self.fc3 = nn.Linear(8, 2)
#
#     def forward(self, atoms_vector, x_mask, edge_index, edge_attr, ):
#         # x, edge_index, edge_attr = atoms_vector, data.edge_index, data.edge_attr,
#         batch_zize = atoms_vector.shape[0]
#         # edge_index = edge_index_mask*edge_index
#         # edge_attr =edge_attr_mask*edge_attr
#         node = []
#         # batch = Batch.from_data_list([Data(x=x,edge_index=edge_index,edge_attr=edge_attr) for x,edge_index,edge_attr in zip(x,edge_index,edge_attr)])
#         for i in range(batch_zize):
#             # print(x[i].shape,edge_index[i].shape,edge_attr[i].shape)
#             n = self.nnconv1(atoms_vector[i], edge_index[i], edge_attr[i])
#             # n = self.gru1(n)
#             # n = self.relu(n)
#             n = self.nnconv2(n, edge_index[i], edge_attr[i])
#             # edge_index[i], edge_attr[i] = sort_edge_index(edge_index[i], edge_attr[i])
#             # n = self.gru2(n)
#             n = n * x_mask[i]
#             n = self.fc2(n)
#             n = self.dropout(n)
#             n = self.relu(n)
#
#             node.append(n)
#         x = torch.stack(node, dim=0)
#         # for i in range(batch_zize):
#         #     x = self.nnconv1(node[i], edge_index[i], edge_attr[i])
#         #     new_node.append(x)
#         # x = self.set2set(x, batch)
#         # 经过全连接层
#
#         return x
#
#
# class cross_layers(nn.Module):
#     def __init__(self, com_channel, pro_channel, channel, attention_dropout=0.05):
#         super(cross_layers, self).__init__()
#         # self.self_atten0 = self_attention(pro_channel)
#         # self.self_atten1 = self_attention(com_channel)
#         # self.cross_atten1 = cross_att(channel)
#         self.dropout = nn.Dropout(attention_dropout)
#         # self.avgpool1 = nn.AdaptiveAvgPool1d(1)
#         # self.avgpool2 = nn.AdaptiveAvgPool1d(1)
#         self.act = nn.ReLU()
#         self.pro_proj = nn.Sequential(
#             nn.Linear(channel, channel),
#             nn.ReLU()
#         )
#         self.com_proj = nn.Sequential(
#             nn.Linear(channel, channel),
#             nn.ReLU()
#         )
#         self.avgpool1 = nn.AdaptiveAvgPool1d(1)
#         self.avgpool2 = nn.AdaptiveAvgPool1d(1)
#         self.pro_proj2 = nn.Sequential(
#             nn.Linear(channel, channel),
#             nn.ReLU()
#         )
#         self.com_proj2 = nn.Sequential(
#             nn.Linear(channel, channel),
#             nn.ReLU()
#         )
#
#     def forward(self, pf, cf, pro, com):
#         pro = torch.cat((pf, pro), dim=1)
#         com = torch.cat((cf, com), dim=1)
#         pro = self.pro_proj(pro)
#         com = self.com_proj(com)
#         # pro = self.self_atten0(pro,pf)
#         # com = self.self_atten1(com,cf)
#         # pro = self.pro_proj2(pro)
#         # com = self.com_proj2(com)
#         # com1 = self.avgpool1(com.permute(0, 2, 1)).squeeze(2)
#         # pro1 = self.avgpool2(pro.permute(0, 2, 1)).squeeze(2)
#         d_max_len = com.shape[1]
#         d_max_feature_a = F.max_pool1d(com.permute(0, 2, 1), kernel_size=d_max_len, stride=1,
#                                        padding=0, dilation=1, ceil_mode=False,
#                                        return_indices=False).squeeze(2)
#         d_avg_feature_a = F.avg_pool1d(com.permute(0, 2, 1), kernel_size=d_max_len, stride=1,
#                                        padding=0, ceil_mode=False).squeeze(2)
#         drug_feature_a = torch.cat([d_max_feature_a, d_avg_feature_a], dim=1)
#
#         d_max_len = cf.shape[1]
#         d_max_feature = F.max_pool1d(cf.permute(0, 2, 1), kernel_size=d_max_len, stride=1,
#                                      padding=0, dilation=1, ceil_mode=False,
#                                      return_indices=False).squeeze(2)
#         d_avg_feature = F.avg_pool1d(cf.permute(0, 2, 1), kernel_size=d_max_len, stride=1,
#                                      padding=0, ceil_mode=False).squeeze(2)
#         drug_feature = torch.cat([d_max_feature, d_avg_feature], dim=1)
#
#         p_max_len = pro.shape[1]
#         p_max_feature_a = F.max_pool1d(pro.permute(0, 2, 1), kernel_size=p_max_len, stride=1,
#                                        padding=0, dilation=1, ceil_mode=False,
#                                        return_indices=False).squeeze(2)
#         p_avg_feature_a = F.avg_pool1d(pro.permute(0, 2, 1), kernel_size=p_max_len, stride=1,
#                                        padding=0, ceil_mode=False).squeeze(2)
#         protein_feature_a = torch.cat([p_max_feature_a, p_avg_feature_a], dim=1)
#
#         p_max_len = pf.shape[1]
#         p_max_feature = F.max_pool1d(pf.permute(0, 2, 1), kernel_size=p_max_len, stride=1,
#                                      padding=0, dilation=1, ceil_mode=False,
#                                      return_indices=False).squeeze(2)
#         p_avg_feature = F.avg_pool1d(pf.permute(0, 2, 1), kernel_size=p_max_len, stride=1,
#                                      padding=0, ceil_mode=False).squeeze(2)
#         protein_feature = torch.cat([p_max_feature, p_avg_feature], dim=1)
#         #
#         iner_f = torch.mul(drug_feature_a, protein_feature_a)
#         pair = torch.cat([drug_feature, iner_f, protein_feature], dim=1)
#
#         # pc_fac = self.cross_atten1(pro1, com1)
#
#         return iner_f


class Swish(nn.Module):
    def __init__(self, inplace=True):
        super(Swish, self).__init__()
        self.inplace = inplace
        self.softmax = nn.Softmax(-1)

    def forward(self, x):
        if self.inplace:
            x.mul_(torch.sigmoid(x))
            return x
        else:
            return x * self.softmax(x) + x


# class self_attention(nn.Module):
#     def __init__(self, dim, num_heads):
#         super(self_attention, self).__init__()
#         self.num_heads = num_heads
#         self.dim = dim
#         self.proj_q1 = nn.Linear(dim, dim * num_heads, bias=False)
#         self.proj_k2 = nn.Linear(dim, dim * num_heads, bias=False)
#         self.proj_v2 = nn.Linear(dim, dim * num_heads, bias=False)
#         self.proj_o = nn.Linear(dim * num_heads, dim)
#
#     def forward(self, x1, x2, mask=None):
#         batch_size, seq_len1, in_dim1 = x1.size()
#         seq_len2 = x2.size(1)
#
#         q1 = self.proj_q1(x1).view(batch_size, seq_len1, self.num_heads, self.dim).permute(0, 2, 1, 3)
#         k2 = self.proj_k2(x2).view(batch_size, seq_len2, self.num_heads, self.dim).permute(0, 2, 3, 1)
#         v2 = self.proj_v2(x2).view(batch_size, seq_len2, self.num_heads, self.dim).permute(0, 2, 1, 3)
#
#         attn = torch.matmul(q1, k2) / self.dim ** 0.5
#
#         if mask is not None:
#             attn = attn.masked_fill(mask == 0, -1e9)
#
#         attn = F.softmax(attn, dim=-1)
#         output = torch.matmul(attn, v2).permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len1, -1)
#         output = self.proj_o(output)
#
#         return output


# class cross_att(nn.Module):
#     def __init__(self, channel):
#         super(cross_att, self).__init__()
#         # self.att0_2 = atten(channel)
#         self.att1 = atten(channel)
#         self.linear_channel1 = nn.Linear(channel*channel, 2)
#         self.act = Swish(True)
#         #self.linear_channel2 = nn.Linear(channel, channel)
#         #self.linear_length1 = nn.Linear(length, length)
#         self.softmax = nn.Softmax(dim=-1)
#         self.dropout = nn.Dropout(0.4)
#
#     def forward(self, mtrA, mtrB):
#         b = mtrA.shape[0]
#         cf_pf = self.act(torch.matmul(mtrA.view(b, -1, 1), mtrB.view(b, 1, -1)).view(b, -1))
#         cf_pf = self.linear_channel1(cf_pf)
#         cf_pf = self.dropout(cf_pf)
#         return cf_pf

# class mutil_head_attention(nn.Module):
#     def __init__(self,head = 8,conv=32):
#         super(mutil_head_attention,self).__init__()
#         self.conv = conv
#         self.head = head
#         self.relu = nn.ReLU()
#         self.tanh = nn.Tanh()
#         self.d_a = nn.Linear(self.conv * 3, self.conv * 3 * head)
#         self.p_a = nn.Linear(self.conv * 3, self.conv * 3 * head)
#         self.scale = torch.sqrt(torch.FloatTensor([self.conv * 3])).cuda()
#
#     def forward(self, drug, protein):
#         bsz, d_ef,d_il = drug.shape
#         bsz, p_ef, p_il = protein.shape
#         drug_att = self.relu(self.d_a(drug.permute(0,2,1))).view(bsz,self.head,d_il,d_ef)
#         protein_att = self.relu(self.p_a(protein.permute(0, 2, 1))).view(bsz,self.head,p_il,p_ef)
#         interaction_map = torch.mean(self.tanh(torch.matmul(drug_att, protein_att.permute(0, 1, 3, 2)) / self.scale),1)
#         Compound_atte = self.tanh(torch.sum(interaction_map, 2)).unsqueeze(1)
#         Protein_atte = self.tanh(torch.sum(interaction_map, 1)).unsqueeze(1)
#         drug = drug * Compound_atte
#         protein = protein * Protein_atte
#         # drug = drug.reshape(bsz,-1)
#         # protein = protein.reshape(bsz,-1)
#         return drug,protein
#



# ================= Cross-modal Attention =================

class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k, d_v, d_model, h=4, dropout=.1):
        super().__init__()
        self.h = h
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.fc_q = nn.Linear(d_k,  h * d_k)
        self.fc_k = nn.Linear(d_k,  h * d_k)
        self.fc_p = nn.Linear(d_v,  h * d_v)
        self.fc_g = nn.Linear(d_v,  h * d_v)
        self.fc_o1 = nn.Linear(h * d_k, d_k)
        self.fc_o2 = nn.Linear(h * d_v, d_v)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, queries, keys, attention_weights=None):
        b_s, nq = queries.shape[:2]
        nk = keys.shape[1]

        u = self.fc_q(queries).view(b_s, nq, self.h, self.d_k).permute(0, 2, 1, 3)
        v = self.fc_k(keys   ).view(b_s, nk, self.h, self.d_k).permute(0, 2, 3, 1)
        p = self.fc_p(keys   ).view(b_s, nk, self.h, self.d_v).permute(0, 2, 1, 3)
        g = self.fc_g(queries).view(b_s, nq, self.h, self.d_v).permute(0, 2, 1, 3)

        att = torch.matmul(u, v) / np.sqrt(self.d_k)
        if attention_weights is not None:
            att = att * attention_weights
        att_p = torch.softmax(att, -1)
        att_p = self.dropout(att_p)

        P = torch.matmul(att_p, p).permute(0, 2, 1, 3).contiguous()
        P = P.view(b_s, nq, self.h * self.d_v)
        P = self.fc_o1(P)

        att_d = torch.softmax(att.permute(0, 1, 3, 2), -1)
        att_d = self.dropout(att_d)
        D = torch.matmul(att_d, g).permute(0, 2, 1, 3).contiguous()
        D = D.view(b_s, nk, self.h * self.d_v)
        D = self.fc_o2(D)
        return P, D


# ================= Main Model =================

class AttentionDTA(nn.Module):
    def __init__(self,
                 protein_MAX_LENGH=1200, protein_kernel=[4, 8, 12],
                 drug_MAX_LENGH=100,   drug_kernel=[4, 6, 8],
                 conv=64, char_dim=128, head_num=8, dropout_rate=0.1,
                 xmr_prob=0.15):
        super().__init__()
        self.dim = char_dim
        self.conv = conv
        self.dropout_rate = dropout_rate
        self.head_num = head_num
        self.drug_MAX_LENGH = drug_MAX_LENGH
        self.drug_kernel = drug_kernel
        self.protein_MAX_LENGH = protein_MAX_LENGH
        self.protein_kernel = protein_kernel

        # ---- Embedding (+1 for [MASK]) ----
        self.protein_vocab_size = 27  # 0:PAD, 1..25, 26:[MASK]
        self.drug_vocab_size    = 66  # 0:PAD, 1..64, 65:[MASK]
        self.protein_mask_id = self.protein_vocab_size - 1
        self.drug_mask_id    = self.drug_vocab_size - 1

        self.protein_embed = nn.Embedding(self.protein_vocab_size, self.dim, padding_idx=0)
        self.drug_embed    = nn.Embedding(self.drug_vocab_size,    self.dim, padding_idx=0)

        # ---- CNN encoders ----
        self.Drug_CNNs = nn.Sequential(
            nn.Conv1d(in_channels=self.dim, out_channels=self.conv,     kernel_size=self.drug_kernel[0]),
            nn.ReLU(),
            nn.Conv1d(in_channels=self.conv, out_channels=self.conv * 2, kernel_size=self.drug_kernel[1]),
            nn.ReLU(),
            nn.Conv1d(in_channels=self.conv * 2, out_channels=self.conv * 3, kernel_size=self.drug_kernel[2]),
            nn.ReLU(),
        )
        self.Protein_CNNs = nn.Sequential(
            nn.Conv1d(in_channels=self.dim, out_channels=self.conv,     kernel_size=self.protein_kernel[0]),
            nn.ReLU(),
            nn.Conv1d(in_channels=self.conv, out_channels=self.conv * 2, kernel_size=self.protein_kernel[1]),
            nn.ReLU(),
            nn.Conv1d(in_channels=self.conv * 2, out_channels=self.conv * 3, kernel_size=self.protein_kernel[2]),
            nn.ReLU(),
        )

        # ---- projection head for contrastive ----
        self.proj_head = nn.Sequential(
            nn.Linear(self.conv * 12, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128)
        )

        # ---- Cross-modal + self-attn ----
        self.cross_modal = ScaledDotProductAttention(self.conv * 3, self.conv * 3, self.conv * 3, head_num)
        self.fc = nn.Sequential(
            nn.Linear(self.conv * 6, self.conv * 6),
            nn.ReLU()
        )
        self.self_attention = nn.MultiheadAttention(self.conv * 6, 4, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(self.conv * 12, 1024),
            nn.Dropout(self.dropout_rate),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.Dropout(self.dropout_rate),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.Dropout(self.dropout_rate),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

        # ---- XMR (token-level) ----
        self.tok_proj_drug    = nn.Linear(self.dim, self.conv * 3)
        self.tok_proj_protein = nn.Linear(self.dim, self.conv * 3)
        self.recon_head_drug    = nn.Linear(self.conv * 6, self.drug_vocab_size)
        self.recon_head_protein = nn.Linear(self.conv * 6, self.protein_vocab_size)
        self.xmr_prob = float(xmr_prob)

        # ---- Graph encoder (2-layer GIN) ----
        # LazyLinear 可以在首次前向时根据 node 特征维度自动初始化参数
        self.gnn_in  = nn.LazyLinear(self.conv * 3)
        self.gnn_eps = nn.Parameter(torch.zeros(1))
        self.gnn_mlp1 = nn.Sequential(nn.Linear(self.conv * 3, self.conv * 3),
                                      nn.ReLU(),
                                      nn.Linear(self.conv * 3, self.conv * 3))
        self.gnn_mlp2 = nn.Sequential(nn.Linear(self.conv * 3, self.conv * 3),
                                      nn.ReLU(),
                                      nn.Linear(self.conv * 3, self.conv * 3))
        self.gnn_pool = nn.Linear(self.conv * 6, self.conv * 3)

        # ---- FiLM 门控 (把图信息注入序列分支) ----
        self.film_gamma = nn.Linear(self.conv * 6, self.conv * 3)  # (g||s) -> gamma
        self.film_beta  = nn.Linear(self.conv * 6, self.conv * 3)  # (g||s) -> beta

    # ----------------- utils -----------------
    @torch.no_grad()
    def _random_mask(self, tokens, valid_mask, mask_id, prob=0.15):
        B, L = tokens.size()
        device = tokens.device
        mask_bool = torch.zeros_like(tokens, dtype=torch.bool, device=device)
        for i in range(B):
            idx = torch.nonzero(valid_mask[i].bool(), as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            n = max(1, int(round(idx.numel() * prob)))
            pick = idx[torch.randperm(idx.numel(), device=device)[:n]]
            mask_bool[i, pick] = True
        masked_tokens = tokens.clone()
        masked_tokens[mask_bool] = mask_id
        return masked_tokens, mask_bool

    def fu_attention(self, atoms_vector, amino_vector, compound_mask, protein_mask):
        # (B, C, L) -> (B, L, C)
        amino_vector = amino_vector.permute(0, 2, 1)
        atoms_vector = atoms_vector.permute(0, 2, 1)
        P, D = self.cross_modal(atoms_vector, amino_vector)        # P:(B,Ld,3C)  D:(B,Lp,3C)
        P = torch.cat([amino_vector, P], dim=1)                    # (B, Lp+Ld, 3C)
        D = torch.cat([D, atoms_vector], dim=1)                    # (B, Lp+Ld, 3C)
        iner = torch.cat([P, D], dim=2)                            # (B, Lp+Ld, 6C)
        iner = self.fc(iner)                                       # (B, Lp+Ld, 6C)
        iner_f, _ = self.self_attention(iner, iner, iner)          # (B, Lp+Ld, 6C)
        iner = iner_f + iner
        return iner

    # --------- build adjacency from edge_index (no PyG) ---------
    def _build_adj(self, edge_index, node_mask_rows):
        # edge_index: (B, 2, E), node_mask_rows: (B, N) bool
        B, N = node_mask_rows.shape
        adj = edge_index.new_zeros((B, N, N), dtype=torch.float32)
        for b in range(B):
            n = int(node_mask_rows[b].sum().item())
            if n <= 0:
                continue
            src = edge_index[b, 0, :]
            dst = edge_index[b, 1, :]
            valid = (src >= 0) & (dst >= 0) & (src < n) & (dst < n)
            src = src[valid].long()
            dst = dst[valid].long()
            adj[b, src, dst] = 1.0
            adj[b, dst, src] = 1.0
        return adj

    # --------- 2-layer GIN encoder ---------
    def _graph_encode(self, node, edge_index, node_mask):
        # node: (B,N,F), node_mask: (B,N,Fmask) -> 行掩码 (B,N)
        node_mask_rows = node_mask.any(dim=2) if node_mask.dim() == 3 else node_mask.bool()
        h = self.gnn_in(node)  # (B,N,3C)
        adj = self._build_adj(edge_index, node_mask_rows)  # (B,N,N)

        # layer 1
        agg = torch.bmm(adj, h)
        h = self.gnn_mlp1((1 + self.gnn_eps) * h + agg)
        h = h * node_mask_rows.unsqueeze(-1).float()
        # layer 2
        agg = torch.bmm(adj, h)
        h = self.gnn_mlp2((1 + self.gnn_eps) * h + agg)
        h = h * node_mask_rows.unsqueeze(-1).float()

        # pooling：mean + max（掩码）
        denom = node_mask_rows.sum(dim=1).clamp(min=1).unsqueeze(-1).float()
        mean_pool = h.sum(dim=1) / denom
        masked_h = h.masked_fill(~node_mask_rows.unsqueeze(-1), float('-inf'))
        max_pool = torch.max(masked_h, dim=1).values
        max_pool = torch.where(torch.isinf(max_pool), torch.zeros_like(max_pool), max_pool)
        g = torch.cat([mean_pool, max_pool], dim=-1)  # (B,6C)
        g = self.gnn_pool(g)  # (B,3C)
        return g

    # ----------------- forward -----------------
    def forward(self, drug, protein, atom, node, edge_index, edge_attr, compound_mask, protein_mask):
        # 1) tokens（备份）：XMR 用
        orig_drug    = drug
        orig_protein = protein

        if self.training and self.xmr_prob > 0:
            drug_for_xmr, drug_mask_pos       = self._random_mask(drug,    compound_mask, self.drug_mask_id,    self.xmr_prob)
            protein_for_xmr, protein_mask_pos = self._random_mask(protein, protein_mask,  self.protein_mask_id, self.xmr_prob)
        else:
            drug_for_xmr, protein_for_xmr = drug, protein
            drug_mask_pos    = torch.zeros_like(drug,    dtype=torch.bool, device=drug.device)
            protein_mask_pos = torch.zeros_like(protein, dtype=torch.bool, device=protein.device)

        # 2) 图分支（分子）
        g_drug = self._graph_encode(node, edge_index, atom)  # (B,3C)

        # 3) 序列分支
        drugembed_cls    = self.drug_embed(orig_drug).permute(0, 2, 1)       # (B, Cemb, Ld)
        proteinembed_cls = self.protein_embed(orig_protein).permute(0, 2, 1) # (B, Cemb, Lp)
        drugConv    = self.Drug_CNNs(drugembed_cls)                          # (B, 3C, Ld')
        proteinConv = self.Protein_CNNs(proteinembed_cls)                    # (B, 3C, Lp')

        # 4) 图-序列门控融合（FiLM）：把 g 注入 drugConv
        s_pool = drugConv.mean(dim=-1)                                       # (B,3C)
        fuse_in = torch.cat([g_drug, s_pool], dim=-1)                        # (B,6C)
        gamma = torch.sigmoid(self.film_gamma(fuse_in))                      # (B,3C)
        beta  = self.film_beta(fuse_in)                                      # (B,3C)
        drugConv_fused = gamma.unsqueeze(-1) * drugConv + beta.unsqueeze(-1) # (B,3C,Ld')

        # 5) 跨模态融合 + 分类
        pair = self.fu_attention(drugConv_fused, proteinConv, compound_mask, protein_mask)  # (B, L', 6C)
        d_max_len = pair.shape[1]
        d_max_feature_a = F.max_pool1d(pair.permute(0, 2, 1), kernel_size=d_max_len, stride=1).squeeze(2)
        d_avg_feature_a = F.avg_pool1d(pair.permute(0, 2, 1), kernel_size=d_max_len, stride=1).squeeze(2)
        rep = torch.cat([d_max_feature_a, d_avg_feature_a], dim=1)           # (B, 12C)
        z = F.normalize(self.proj_head(rep), dim=1)                          # (B, 128)
        logits = self.classifier(rep)                                        # (B, 2)

        # 6) 训练期返回辅助信息（XMR + GSC）
        aux = {'g_repr': g_drug, 's_repr': s_pool}
        if self.training and self.xmr_prob > 0:
            drug_emb_masked    = self.drug_embed(drug_for_xmr)
            protein_emb_masked = self.protein_embed(protein_for_xmr)
            drug_tok    = self.tok_proj_drug(drug_emb_masked)
            protein_tok = self.tok_proj_protein(protein_emb_masked)
            P_tok, D_tok = self.cross_modal(drug_tok, protein_tok)
            drug_tok_repr    = torch.cat([drug_tok,    P_tok], dim=2)
            protein_tok_repr = torch.cat([protein_tok, D_tok], dim=2)
            drug_recon_logits    = self.recon_head_drug(drug_tok_repr)
            protein_recon_logits = self.recon_head_protein(protein_tok_repr)

            aux.update(
                drug_logits=drug_recon_logits,
                prot_logits=protein_recon_logits,
                drug_targets=orig_drug,
                prot_targets=orig_protein,
                drug_mask=drug_mask_pos,
                prot_mask=protein_mask_pos
            )
            return logits, z, aux

        return logits, z