import argparse
import re
from itertools import permutations

import math
from math import sqrt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tqdm

from models.utils.dataset import ReconstructDataset
from models.utils.torch_utility import get_gpu, EarlyStoppingTorch
from models.IGN_PerimidFormer import *


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.

        if d_model % 2 != 0:
            d_model = d_model + 1

        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class Temporal_Embedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(Temporal_Embedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)

class PositionEmbedding(nn.Module):
    def __init__(self, configs):
        super(PositionEmbedding, self).__init__()
        self.position_embedding = PositionalEmbedding(d_model=configs.chan_in)
        self.dropout = nn.Dropout(p=configs.dropout)

    def forward(self, x):

        even_channels = True
        # For solving the problem of position embedding of odd channels
        if x.shape[-1] % 2 != 0:
            zero_channel = torch.zeros(x.shape[0], x.shape[1], x.shape[2], 1).to(x.device)
            x = torch.cat([x, zero_channel], dim=-1)
            even_channels = False

        num_seg = x.shape[1]
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))

        x = x + self.position_embedding(x)

        x = torch.reshape(x, (-1, num_seg, x.shape[1], x.shape[2]))

        if not even_channels:
            x = x[..., :-1]

        return self.dropout(x)

class TemporalEmbedding(nn.Module):
    def __init__(self, configs):
        super(TemporalEmbedding, self).__init__()

        self.temporal_embedding = Temporal_Embedding(d_model=configs.chan_in, embed_type=configs.embed, freq=configs.freq) if configs.embed != 'timeF' else TimeFeatureEmbedding(
            d_model=configs.chan_in, embed_type=configs.embed, freq=configs.freq)

    def forward(self, x, x_mark):
        x = x + self.temporal_embedding(x_mark)

        return x


# mask for periodic pyramid
def mask_and_indexes(components_per_level):

    all_comp_num = np.lcm.reduce(components_per_level)
    inclu_rela = np.zeros((len(components_per_level), all_comp_num)).astype(int)

    d = 0
    for i, components in enumerate(components_per_level):
        compent_length = all_comp_num // components

        for j in range(components):
            start_idx = j * compent_length
            end_idx = (j + 1) * compent_length
            inclu_rela[i, start_idx:end_idx] = d
            d += 1

    max_ind = inclu_rela[-1, -1]
    mask_metric = np.zeros((max_ind + 1, max_ind + 1)).astype(int)
    mask_metric[0, 0] = 1

    indexes = []
    indexes_layer_all = []

    #
    for i in range(len(components_per_level)):
        if i == 0:
            continue
        unique_elements_above = np.unique(inclu_rela[i - 1, :])
        unique_elements_down = np.unique(inclu_rela[i, :])
        permutations_result = list(permutations(unique_elements_down, 2))
        idx1, idx2 = np.array(permutations_result).T
        mask_metric[idx1, idx2] = 1

        indexes_layer = []

        #  Inclusion relationship of components in neighboring levels
        for j_down, seg_id_down in enumerate(range(unique_elements_down[0], unique_elements_down[-1] + 1)):
            mask_metric[seg_id_down, seg_id_down] = 1
            branch_number = 0
            for j_above, seg_id_above in enumerate(range(unique_elements_above[0], unique_elements_above[-1] + 1)):
                indices = np.where(inclu_rela[i, :] == seg_id_down)[0]
                indices_above = np.where(inclu_rela[i - 1, :] == seg_id_above)[0]
                if (((indices[0] >= indices_above[0]) and (indices[-1] <= indices_above[-1])) or  # The case where a component in the lower level is completely contained in a component in the upper level
                        ((indices[0] <= indices_above[-1]) and (
                                indices[-1] >= indices_above[-1])) or  # The case where a component of the lower level is semi-contained in a component of the upper level
                        ((indices[0] <= indices_above[0]) and (indices[-1] >= indices_above[0]))):  # The case where a lower component and a half are contained in the head of an upper component
                    mask_metric[seg_id_above, seg_id_down] = 1
                    mask_metric[seg_id_down, seg_id_above] = 1
                    branch_number += 1

                    indexes_layer.append([seg_id_above, seg_id_down])

                    continue
                else:
                    continue
        if i == 1:
            indexes = indexes_layer
            indexes_layer_all.append(indexes_layer)
            continue
        indexes_layer_all.append(indexes_layer)

        count_dict = {}
        for sublist in indexes_layer:
            first_element = sublist[0]
            count_dict[first_element] = count_dict.get(first_element, 0) + 1

        indexs_temporary = []

        for ii, index_list in enumerate(indexes):
            key_value = index_list[-1]
            indices_with_first_element = [index for index, sublist in enumerate(indexes_layer) if
                                          sublist[0] == key_value]

            for repeated_index in indices_with_first_element:
                new_list = indexes[ii][0:-1] + indexes_layer[repeated_index]
                indexs_temporary.append(new_list)
        indexes = indexs_temporary

    indexes = np.array(indexes)

    mask_metric = torch.tensor(mask_metric)
    indexes = torch.tensor(indexes)
    mask_metric = (1 - mask_metric).bool()
    indexes = indexes.unsqueeze(0).unsqueeze(3)

    return mask_metric, indexes


class RegularMask():
    def __init__(self, mask):
        mask = mask.unsqueeze(1).unsqueeze(1)
        self._mask = mask

    @property
    def mask(self):
        return self._mask


class EncoderLayer(nn.Module):
    """ Compose with two layers """

    def __init__(self, d_model, d_inner, n_head, dropout=0.1, normalize_before=True):
        super(EncoderLayer, self).__init__()

        self.slf_attn = AttentionLayer(
            FullAttention(mask_flag=True, factor=0,
                          attention_dropout=dropout, output_attention=False),
            d_model, n_head)
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, dropout=dropout, normalize_before=normalize_before)

    def forward(self, enc_input, slf_attn_mask=None):
        attn_mask = RegularMask(slf_attn_mask)
        enc_output, _ = self.slf_attn(
            enc_input, enc_input, enc_input, attn_mask=attn_mask)
        enc_output = enc_output + enc_input
        enc_output = self.pos_ffn(enc_output)
        return enc_output


class Encoder(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(self, configs):
        super().__init__()

        self.layers = nn.ModuleList([
            EncoderLayer(configs.d_model, configs.d_model, configs.n_heads, dropout=configs.dropout,
                         normalize_before=False) for _ in range(configs.layers)
        ])


    def forward(self, chan_in, components_per_level, task):

        chan_in = chan_in.permute(0, 1, 3, 2)
        channels_num = chan_in.shape[2]
        mask, indexes = mask_and_indexes(components_per_level)
        mask = mask.repeat(len(chan_in), 1, 1).to(chan_in.device)

        # multilayer
        for i in range(len(self.layers)):
            chan_in = self.layers[i](chan_in, mask)

        enc_out = chan_in.permute(0, 2, 1, 3)
        enc_out = torch.reshape(enc_out, (enc_out.shape[0] * enc_out.shape[1], enc_out.shape[2], enc_out.shape[3]))

        # Classification task do not use periodic feature flows
        if task != 'classification':
            num_of_branches = indexes.shape[1]
            indexes = indexes.repeat(enc_out.size(0), 1, 1, enc_out.size(2)).to(enc_out.device)
            indexes = indexes.view(enc_out.size(0), -1, enc_out.size(2))
            all_enc = torch.gather(enc_out, 1, indexes)
            enc_out = all_enc.view(enc_out.size(0), num_of_branches, -1) # [batch_size, num_of_periodic_feature_flows, dimension_of_flow]

        enc_out = torch.reshape(enc_out, (-1, channels_num, enc_out.shape[-2], enc_out.shape[-1]))

        return enc_out


class PositionwiseFeedForward(nn.Module):
    """ Two-layer position-wise feed-forward neural network. """

    def __init__(self, d_in, d_hid, dropout=0.1, normalize_before=True):
        super().__init__()

        self.normalize_before = normalize_before

        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)

        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)

        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual

        if not self.normalize_before:
            x = self.layer_norm(x)
        return x


class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, W, H, E = queries.shape
        _, S, _, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        # Compute scores
        scores = torch.einsum("blwhe,bswhe->bhwls", queries, keys)

        # Apply mask if applicable
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, W, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        # Apply softmax and dropout
        A = self.dropout(torch.softmax(scale * scores, dim=-1))

        # Compute the weighted sum of values
        V = torch.einsum("bhwls,bswhd->blwhd", A, values)

        # If output_attention is True, return attention weights as well
        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, W, _ = queries.shape
        _, S, _, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, W, H, -1)
        keys = self.key_projection(keys).view(B, S, W, H, -1)
        values = self.value_projection(values).view(B, S, W, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )
        out = out.view(B, L, W, -1)

        return self.out_projection(out), attn


def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)

    top_list = torch.sort(top_list, descending=False).values

    # Make sure the first level is the original time series itself
    if top_list[0] != 1:
        top_list = torch.cat(
            [torch.tensor([1]).to(top_list.device), top_list[:-1]])

    top_list = top_list.detach().cpu().numpy()
    top_list = top_list[top_list != 0]
    top_list = np.unique(top_list)
    if len(top_list) == 1:
        top_list = np.append(top_list, top_list[0] * 2)
    period = x.shape[1] // top_list

    unique_period, unique_index = np.unique(period, return_index=True)
    unique_period = np.sort(unique_period)[::-1]

    return unique_period


class Peri_mid_const(nn.Module):
    def __init__(self, configs):
        super(Peri_mid_const, self).__init__()
        self.k = configs.top_k
        self.projection = nn.Linear(configs.seq_len, configs.d_model)

    def forward(self, x):
        B, L, C = x.size()
        period_list = FFT_for_Period(x, self.k)

        levels = []
        components_per_level = []
        for i in range(len(period_list)):
            period = period_list[i]

            if L % period != 0:
                remainder = L % period
                length = L - remainder
                x = x[:, :-remainder, :]
            else:
                length = L

            # split into components
            components_num = int(length / period)
            components_per_level.append(components_num)
            components_size = int(length // components_num)
            components = [x[:, i * components_size:(i + 1) * components_size, :] for i in range(components_num)]

            components_uniform_size = []
            for component in components:
                component = component.permute(0, 2, 1)
                component_length = component.shape[-1]
                original_length = L

                # padding to original length
                if component_length < original_length:
                    padding_size = original_length - component_length
                    padding = torch.zeros((component.shape[:-1] + (padding_size,)), device=component.device)
                    component = torch.cat((component, padding), dim=-1)

                component = self.projection(component)
                component = component.permute(0, 2, 1)
                components_uniform_size.append(component)

            levels = levels + components_uniform_size

        peri_mid = torch.stack(levels, dim=-1)
        peri_mid = peri_mid.permute(0, 3, 1, 2)
        return peri_mid, components_per_level


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.top_k = configs.top_k
        self.peri_mid_const = Peri_mid_const(configs)
        self.feature_flows_dim = configs.feature_flows_dim
        self.peri_midformer = Encoder(configs)
        self.position_embedding = PositionEmbedding(configs)
        self.temporal_embedding = TemporalEmbedding(configs)
        self.layer = configs.layers
        self.decompsition = series_decomp(configs.moving_avg)
        self.projection_trend = nn.Linear(self.seq_len, self.label_len + self.pred_len)
        self.dropout = nn.Dropout(p=configs.dropout)

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(self.d_model * self.top_k, self.label_len + self.pred_len, bias=True)

        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(self.d_model * self.top_k, self.pred_len + self.seq_len, bias=True)

        if self.task_name == 'classification':
            self.projection = nn.Linear(self.feature_flows_dim, configs.num_class)

    def forecast(self, x_enc, x_mark_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        # time series decompsition
        seasonal_part, trend_part = self.decompsition(x_enc)
        enc_in = seasonal_part

        # temporal embedding
        if x_mark_enc is not None:
            enc_in = self.temporal_embedding(enc_in, x_mark_enc)

        # Mapping trend part to target length
        trend_part = trend_part.permute(0, 2, 1)
        trend_part = self.projection_trend(trend_part)
        trend_part = trend_part.permute(0, 2, 1)

        enc_in, components_per_level = self.peri_mid_const(enc_in)

        enc_in = self.position_embedding(enc_in)

        enc_out = self.peri_midformer(enc_in, components_per_level, self.configs.task_name)

        enc_out_dim = enc_out.shape[-1]
        target_dim = self.d_model * self.top_k
        if enc_out_dim < target_dim:
            padding_size = target_dim - enc_out_dim
            padding = torch.zeros((enc_out.shape[:-1] + (padding_size,)), device=enc_out.device)
            enc_out = torch.cat((enc_out, padding), dim=-1)

        periodic_feature_flows = self.projection(enc_out)
        periodic_feature_flows_aggration = torch.mean(periodic_feature_flows, dim=-2)
        dec_out = periodic_feature_flows_aggration.permute(0, 2, 1)

        # add trend part
        dec_out = dec_out + trend_part

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.configs.label_len + self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.configs.label_len + self.pred_len, 1))

        return dec_out

    def imputation(self, x_enc, x_mark_enc):

        #  pre-interpolation
        x_enc_np = x_enc.detach().cpu().numpy()
        zero_indices = np.where(x_enc_np[:, :, :] == 0)
        interpolated_x_enc = np.copy(x_enc_np)
        for sample_idx, time_idx, channel_idx in zip(*zero_indices):
            non_zero_indices = np.nonzero(x_enc_np[sample_idx, :, channel_idx])[0]
            before_non_zero_idx = non_zero_indices[non_zero_indices < time_idx][-1] if len(
                non_zero_indices[non_zero_indices < time_idx]) > 0 else None
            after_non_zero_idx = non_zero_indices[non_zero_indices > time_idx][0] if len(
                non_zero_indices[non_zero_indices > time_idx]) > 0 else None
            if before_non_zero_idx is not None and after_non_zero_idx is not None:
                interpolated_value = (x_enc_np[sample_idx, before_non_zero_idx, channel_idx] + x_enc_np[
                    sample_idx, after_non_zero_idx, channel_idx]) / 2
            elif before_non_zero_idx is None:
                interpolated_value = x_enc_np[sample_idx, after_non_zero_idx, channel_idx]
            elif after_non_zero_idx is None:
                interpolated_value = x_enc_np[sample_idx, before_non_zero_idx, channel_idx]
            interpolated_x_enc[sample_idx, time_idx, channel_idx] = interpolated_value
        x_enc = torch.tensor(interpolated_x_enc).to(x_enc.device)

        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        # time series decompsition
        seasonal_part, trend_part = self.decompsition(x_enc)
        enc_in = seasonal_part

        # temporal embedding
        if x_mark_enc is not None:
            enc_in = self.temporal_embedding(enc_in, x_mark_enc)

        enc_in, components_per_level = self.peri_mid_const(enc_in)

        enc_in = self.position_embedding(enc_in)

        enc_out = self.peri_midformer(enc_in, components_per_level, self.configs.task_name)

        enc_out_dim = enc_out.shape[-1]
        target_dim = self.d_model * self.top_k
        if enc_out_dim < target_dim:
            padding_size = target_dim - enc_out_dim
            padding = torch.zeros((enc_out.shape[:-1] + (padding_size,)), device=enc_out.device)
            enc_out = torch.cat((enc_out, padding), dim=-1)

        periodic_feature_flows = self.projection(enc_out)
        periodic_feature_flows_aggration = torch.mean(periodic_feature_flows, dim=-2)
        dec_out = periodic_feature_flows_aggration.permute(0, 2, 1)

        # add trend part
        dec_out = dec_out + trend_part

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))

        return dec_out

    def anomaly_detection(self, x_enc, x_mark_enc):

        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        # time series decompsition
        seasonal_part, trend_part = self.decompsition(x_enc)
        enc_in = seasonal_part

        # temporal embedding
        if x_mark_enc is not None:
            enc_in = self.temporal_embedding(enc_in, x_mark_enc)

        enc_in, components_per_level = self.peri_mid_const(enc_in)

        enc_in = self.position_embedding(enc_in)

        enc_out = self.peri_midformer(enc_in, components_per_level, self.configs.task_name)

        enc_out_dim = enc_out.shape[-1]
        target_dim = self.d_model * self.top_k
        if enc_out_dim < target_dim:
            padding_size = target_dim - enc_out_dim
            padding = torch.zeros((enc_out.shape[:-1] + (padding_size,)), device=enc_out.device)
            enc_out = torch.cat((enc_out, padding), dim=-1)

        periodic_feature_flows = self.projection(enc_out)
        periodic_feature_flows_aggration = torch.mean(periodic_feature_flows, dim=-2)
        dec_out = periodic_feature_flows_aggration.permute(0, 2, 1)

        # add trend part
        dec_out = dec_out + trend_part
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))

        return dec_out

    def classification(self, x_enc):

        enc_in, components_per_level = self.peri_mid_const(x_enc)
        enc_in = self.position_embedding(enc_in)
        enc_out = self.peri_midformer(enc_in, components_per_level, self.configs.task_name)
        enc_out = enc_out.reshape(enc_out.shape[0], -1)

        current_dim = enc_out.shape[-1]
        # In order to reduce the computational effort, the target dimension is set
        target_dim = self.configs.feature_flows_dim
        if current_dim < target_dim:
            padding_size = target_dim - current_dim
            padding = torch.zeros((enc_out.shape[:-1] + (padding_size,)), device=enc_out.device)
            enc_out = torch.cat((enc_out, padding), dim=-1)
        elif current_dim > target_dim:
            if enc_out.dim() == 1:
                enc_out = enc_out.unsqueeze(0)
            adaptive_pool = torch.nn.AdaptiveMaxPool1d(output_size=target_dim)
            enc_out = adaptive_pool(enc_out.unsqueeze(1)).squeeze(1)

        output = self.projection(enc_out)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc)
            return dec_out  # [B, L, C]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc)
            return dec_out  # [B, L, C]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc, x_mark_enc)
            return dec_out  # [B, L, C]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc)
            return dec_out  # [B, N]
        return None


class PerimidFormer(nn.Module):
    def __init__(self,
                 lr=0.001,
                 feature=55,
                 window=50,
                 patience=3,
                 num_epoch=100,
                 validation_size=0.2,
                 batch_size=64,
                 idem_weight=0.1,
                 tight_weight=0.1,
                 alpha=1.1,
                 device=None):
        super().__init__()

        self.lr = lr
        self.n_feats = feature
        self.n_window = window
        self.patience = patience
        self.num_epoch = num_epoch
        self.criterion = nn.MSELoss(reduction='none')
        self.batch_size = batch_size
        self.validation_size = validation_size
        self.idem_weight = idem_weight
        self.tight_weight = tight_weight
        self.alpha = alpha
        self.device = device
        self.cuda = True
        # self.device = get_gpu(self.cuda)

        # Additional parameters
        parser = argparse.ArgumentParser(description='PerimidFormer')
        parser.add_argument('--task_name', type=str, default='anomaly_detection',
                            help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
        parser.add_argument('--seq_len', type=int, default=self.n_window, help='input sequence length')
        parser.add_argument('--label_len', type=int, default=48, help='start token length')
        parser.add_argument('--pred_len', type=int, default=0, help='prediction sequence length')
        parser.add_argument('--top_k', type=int, default=3, help='num of most significant frequencies')
        parser.add_argument('--chan_in', type=int, default=self.n_feats, help='input channel size')
        parser.add_argument('--d_model', type=int, default=8, help='dimension of model')
        parser.add_argument('--feature_flows_dim', type=int, default=512, help='feature flows dim')
        parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
        parser.add_argument('--layers', type=int, default=3, help='num of model layers')
        parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
        parser.add_argument('--factor', type=int, default=3, help='attn factor')
        parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
        parser.add_argument('--embed', type=str, default='timeF',
                            help='time features encoding, options:[timeF, fixed, learned]')
        parser.add_argument('--activation', type=str, default='gelu', help='activation')
        parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
        parser.add_argument('--freq', type=str, default='h',
                            help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
        self.args = parser.parse_known_args()[0]

        self.model = Model(self.args).to(self.device)
        self.model_copy = Model(self.args).requires_grad_(False).to(self.device)
        self.ign = IdempotentLoss(
            idem_weight=self.idem_weight,
            tight_weight=self.tight_weight,
            loss_tight_clamp_ratio=self.alpha,
            model=self.model_copy
        )

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)
        self.early_stopping = EarlyStoppingTorch(None, patience=self.patience)

    def fit(self, data):

        tsTrain = data[:int((1 - self.validation_size) * len(data))]
        tsValid = data[int((1 - self.validation_size) * len(data)):]

        train_loader = DataLoader(
            dataset=ReconstructDataset(tsTrain, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=True
        )

        valid_loader = DataLoader(
            dataset=ReconstructDataset(tsValid, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=False
        )

        for epoch in range(0, self.num_epoch):
            # Train
            self.model.train(mode=True)
            loop = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), leave=True)

            for i, (input_data, _) in loop:
                input = input_data.float().to(self.device)
                output = self.model(input, None, None, None)

                # IGN part
                idem_and_tight_loss = self.ign(input_data=input, output_data=output, training_model=self.model)

                rec_loss = self.criterion(output, input)
                loss = torch.mean(rec_loss) + idem_and_tight_loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()

            # Validation
            self.model.eval()
            avg_loss_val = 0
            loop = tqdm.tqdm(enumerate(valid_loader), total=len(valid_loader), leave=True)
            with torch.no_grad():
                for i, (input_data, _) in loop:
                    input = input_data.float().to(self.device)
                    output = self.model(input, None, None, None)

                    # IGN part
                    idem_and_tight_loss = self.ign(input_data=input, output_data=output, training_model=self.model)

                    rec_loss = self.criterion(output, input)
                    loss = torch.mean(rec_loss) + idem_and_tight_loss
                    avg_loss_val += loss.cpu().item()
                    loop.set_description(f"Validation Epoch [{epoch + 1}/{self.num_epoch}]")
                    loop.set_postfix(loss=loss.item(), avg_loss_val=avg_loss_val / (epoch + 1))

            avg_loss = avg_loss_val / len(valid_loader)
            self.early_stopping(avg_loss, self.model)
            if self.early_stopping.early_stop:
                print("Early stopping")
                break

    def decision_function(self, data):
        test_loader = DataLoader(
            dataset=ReconstructDataset(data, window_size=self.n_window),
            batch_size=self.batch_size,
            shuffle=False
        )

        self.model.eval()
        scores = []
        loop = tqdm.tqdm(enumerate(test_loader), total=len(test_loader), leave=True)

        with torch.no_grad():
            for i, (input_data, _) in loop:
                input = input_data.float().to(self.device)
                output = self.model(input, None, None, None)
                rec_loss = self.criterion(output.reshape(-1, self.n_feats * self.n_window),
                                          input.reshape(-1, self.n_feats * self.n_window))
                loss = torch.mean(rec_loss, axis=-1)
                scores.append(loss.cpu())

        scores = torch.cat(scores, dim=0)
        scores = scores.numpy()

        self.__anomaly_score = scores

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]] * math.ceil((self.win_size - 1) / 2) +
                                            list(self.__anomaly_score) + [self.__anomaly_score[-1]] * (
                                                    (self.win_size - 1) // 2))

        return self.__anomaly_score

