import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# MMSE去噪器
class MMSEdenoiser(nn.Module):
    def __init__(self, N_t):
        super(MMSEdenoiser, self).__init__()
        self.N_t = N_t

    def forward(self, r, tau_sq):
        constellation = torch.tensor([1 / np.sqrt(2), -1 / np.sqrt(2)], device=r.device)

        batch_size = r.shape[0]
        r_reshaped = r.view(batch_size, 2, self.N_t)
        tau_sq_reshaped = tau_sq.view(batch_size, 1, 1)

        x_hat = torch.zeros_like(r_reshaped)

        for i in range(2):
            r_expanded = r_reshaped[:, i, :].unsqueeze(-1)  # [batch, N_t, 1]
            # 计算每个符号的可能性
            probs = torch.exp(-0.5 * (r_expanded - constellation) ** 2 / tau_sq_reshaped)

            # 计算后验均值
            denominator = torch.sum(probs, dim=-1, keepdim=True)
            numerator = torch.sum(probs * constellation, dim=-1, keepdim=True)
            x_hat[:, i, :] = (numerator / denominator).squeeze(-1)

        x_hat = x_hat.view(batch_size, -1)
        return x_hat


# OAMP-Net层
class OAMPLayer(nn.Module):
    def __init__(self, N_t, N_r):
        super(OAMPLayer, self).__init__()
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.theta = nn.Parameter(torch.tensor(1.0))
        self.N_t = N_t
        self.N_r = N_r
        self.denoiser = MMSEdenoiser(N_t)

    def forward(self, x_hat, H, y, noise_power):
        batch_size = x_hat.shape[0]

        # 计算H^T H
        HTH = torch.bmm(H.transpose(1, 2), H)  # [batch, 2*N_t, 2*N_t]

        # 计算残差和v_sq
        Hx = torch.bmm(H, x_hat.unsqueeze(-1)).squeeze(-1)  # [batch, 2*N_r]
        H_residual = y - Hx
        numerator = torch.norm(H_residual, dim=1) ** 2 - 2 * self.N_r * noise_power

        # 迹计算
        trace_HTH = torch.diagonal(HTH, dim1=-2, dim2=-1).sum(dim=1)  # [batch]
        v_sq = numerator / trace_HTH
        v_sq = torch.clamp(v_sq, min=1e-9)

        # 计算W_tilde (LMMSE矩阵)
        HHT = torch.bmm(H, H.transpose(1, 2))  # [batch, 2*N_r, 2*N_r]

        # 修改：确保矩阵求逆维度正确
        I_N = torch.eye(2 * self.N_r, device=H.device).unsqueeze(0).repeat(batch_size, 1, 1)
        matrix_to_inv = v_sq.view(-1, 1, 1) * HHT + 0.5 * noise_power * I_N

        # 使用伪逆
        try:
            W_tilde = v_sq.view(-1, 1, 1) * torch.bmm(H.transpose(1, 2), torch.linalg.pinv(matrix_to_inv))
        except:
            # 如果伪逆失败，使用正则化
            reg = 1e-6 * torch.eye(2 * self.N_r, device=H.device).unsqueeze(0)
            matrix_to_inv_reg = matrix_to_inv + reg
            W_tilde = v_sq.view(-1, 1, 1) * torch.bmm(H.transpose(1, 2), torch.linalg.pinv(matrix_to_inv_reg))

        # 计算W_t
        W_tilde_H = torch.bmm(W_tilde, H)  # [batch, 2*N_t, 2*N_t]
        trace_WtH = torch.diagonal(W_tilde_H, dim1=-2, dim2=-1).sum(dim=1)  # [batch]
        W_t = (2 * self.N_t / trace_WtH).view(-1, 1, 1) * W_tilde

        # 计算r_t
        residual = y - torch.bmm(H, x_hat.unsqueeze(-1)).squeeze(-1)
        W_t_residual = torch.bmm(W_t, residual.unsqueeze(-1)).squeeze(-1)
        r_t = x_hat + self.gamma * W_t_residual

        # 计算tau_sq
        I_M = torch.eye(2 * self.N_t, device=H.device).unsqueeze(0).repeat(batch_size, 1, 1)
        B_t = I_M - self.theta * torch.bmm(W_t, H)
        BBt = torch.bmm(B_t, B_t.transpose(1, 2))
        trace_BBt = torch.diagonal(BBt, dim1=-2, dim2=-1).sum(dim=1)

        WWt = torch.bmm(W_t, W_t.transpose(1, 2))
        trace_WWt = torch.diagonal(WWt, dim1=-2, dim2=-1).sum(dim=1)

        tau_sq = (1 / (2 * self.N_t)) * trace_BBt * v_sq + (self.theta ** 2 * noise_power / (4 * self.N_t)) * trace_WWt

        # MMSE去噪
        x_hat_next = self.denoiser(r_t, tau_sq.unsqueeze(1))

        return x_hat_next, v_sq


# OAMP-Net
class OAMPNet(nn.Module):
    def __init__(self, num_layers, N_t, N_r):
        super(OAMPNet, self).__init__()
        self.num_layers = num_layers
        self.N_t = N_t
        self.N_r = N_r
        self.layers = nn.ModuleList([OAMPLayer(N_t, N_r) for _ in range(num_layers)])

    def forward(self, H, y, noise_power):
        batch_size = H.shape[0]
        x_hat = torch.zeros(batch_size, 2 * self.N_t, device=H.device)

        for layer in self.layers:
            x_hat, v_sq = layer(x_hat, H, y, noise_power)

        return x_hat


# 传统MMSE检测器
class MMSE_Detector:
    def __init__(self, N_t, N_r):
        self.N_t = N_t
        self.N_r = N_r

    def detect(self, H, y, noise_power):
        """
        MMSE检测算法
        Input:
        y: 接收信号 Tensor(shape=(batch_size, 2*N_r))
        H: 信道矩阵 Tensor(shape=(batch_size, 2*N_r, 2*N_t))
        noise_power: 噪声功率 Tensor(shape=(batch_size))
        Output:
        x_hat: MMSE检测输出 Tensor(shape=(batch_size, 2*N_t))
        """
        batch_size = H.shape[0]

        # H^T y
        H_transpose = H.transpose(1, 2)  # [batch, 2*N_t, 2*N_r]
        Hty = torch.bmm(H_transpose, y.unsqueeze(-1)).squeeze(-1)  # [batch, 2*N_t]

        # H^T H
        HtH = torch.bmm(H_transpose, H)  # [batch, 2*N_t, 2*N_t]

        # (H^T H + (σ^2/2) I)^(-1)
        I = torch.eye(2 * self.N_t, device=H.device).unsqueeze(0).repeat(batch_size, 1, 1)
        noise_term = (noise_power / 2).view(-1, 1, 1) * I
        matrix_to_inv = HtH + noise_term

        # 矩阵求逆
        try:
            HtH_inv = torch.linalg.inv(matrix_to_inv)
        except:
            # 如果求逆失败，使用伪逆
            HtH_inv = torch.linalg.pinv(matrix_to_inv)

        # MMSE检测
        x_hat = torch.bmm(HtH_inv, Hty.unsqueeze(-1)).squeeze(-1)

        return x_hat


# 传统ZF检测器
class ZF_Detector:
    def __init__(self, N_t, N_r):
        self.N_t = N_t
        self.N_r = N_r

    def detect(self, H, y):
        """
        ZF检测算法
        Input:
        y: 接收信号 Tensor(shape=(batch_size, 2*N_r))
        H: 信道矩阵 Tensor(shape=(batch_size, 2*N_r, 2*N_t))
        Output:
        x_hat: ZF检测输出 Tensor(shape=(batch_size, 2*N_t))
        """
        batch_size = H.shape[0]

        # H^T y
        H_transpose = H.transpose(1, 2)  # [batch, 2*N_t, 2*N_r]
        Hty = torch.bmm(H_transpose, y.unsqueeze(-1)).squeeze(-1)  # [batch, 2*N_t]

        # H^T H
        HtH = torch.bmm(H_transpose, H)  # [batch, 2*N_t, 2*N_t]

        # (H^T H)^(-1)
        try:
            HtH_inv = torch.linalg.inv(HtH)
        except:
            # 如果求逆失败，使用伪逆
            HtH_inv = torch.linalg.pinv(HtH)

        # ZF检测
        x_hat = torch.bmm(HtH_inv, Hty.unsqueeze(-1)).squeeze(-1)

        return x_hat
# ================================
#  传统 OAMP 检测器 (无深度学习版本)
# ================================
class OAMP_Detector:
    def __init__(self, N_t, N_r, T=10):
        """
        N_t: 发射天线数
        N_r: 接收天线数
        T:   迭代次数
        """
        self.N_t = N_t
        self.N_r = N_r
        self.T = T

    def qpsk_mmse_denoiser(self, r, tau2):
        """
        QPSK MMSE 去噪器
        r:    [batch, 2*N_t]
        tau2: [batch]
        """
        batch = r.shape[0]

        # QPSK 星座
        const = torch.tensor([1/np.sqrt(2), -1/np.sqrt(2)], device=r.device)

        r2 = r.view(batch, 2, self.N_t)  # [B, 2, Nt]
        tau2 = tau2.view(batch, 1, 1)

        post = torch.zeros_like(r2)

        for i in range(2):   # real + imag
            r_exp = r2[:, i, :].unsqueeze(-1)   # [B, Nt, 1]
            prob = torch.exp(-0.5 * (r_exp - const)**2 / tau2)

            num = torch.sum(prob * const, dim=-1, keepdim=True)
            den = torch.sum(prob, dim=-1, keepdim=True)

            post[:, i, :] = (num / den).squeeze(-1)

        return post.view(batch, -1)

    def detect(self, H, y, noise_power):
        """
        H: [batch, 2*N_r, 2*N_t]
        y: [batch, 2*N_r]
        noise_power: [batch]
        """
        batch = H.shape[0]

        # 初始化
        x_hat = torch.zeros(batch, 2*self.N_t, device=H.device)
        v2 = torch.ones(batch, device=H.device)

        HTH = torch.bmm(H.transpose(1, 2), H)               # [B, 2Nt, 2Nt]
        HHT = torch.bmm(H, H.transpose(1, 2))               # [B, 2Nr, 2Nr]

        I_Nr = torch.eye(2*self.N_r, device=H.device).unsqueeze(0)

        for t in range(self.T):

            # =============== 1. LMMSE 线性步骤 ==================
            mat = v2.view(-1,1,1)*HHT + (noise_power/2).view(-1,1,1)*I_Nr
            mat_inv = torch.linalg.pinv(mat)

            W = v2.view(-1,1,1) * torch.bmm(H.transpose(1,2), mat_inv)  # [B, 2Nt, 2Nr]

            # 计算 r_t
            res = y - torch.bmm(H, x_hat.unsqueeze(-1)).squeeze(-1)
            r_t = x_hat + torch.bmm(W, res.unsqueeze(-1)).squeeze(-1)

            # 迹计算 (div)
            WH = torch.bmm(W, H)       # [B, 2Nt, 2Nt]
            div = torch.diagonal(WH, dim1=-2, dim2=-1).sum(-1) / (2*self.N_t)

            # 更新 tau²
            tau2 = (v2 - (v2**2)*div) + noise_power / (2*self.N_t)

            # =============== 2. 非线性 MMSE 去噪 =================
            x_post = self.qpsk_mmse_denoiser(r_t, tau2)

            # =============== 3. 更新 v² ===========================
            v2 = torch.mean((x_post - r_t)**2, dim=1)

            x_hat = x_post

        return x_hat
