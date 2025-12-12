
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# 生成符号
def generate_symbols(batch_size, N_t, mod_type='QPSK'):
    if mod_type == 'QPSK':
        constellation = torch.tensor([1.0, -1.0], dtype=torch.float32) / np.sqrt(2)
        indices_real = torch.randint(0, 2, (batch_size, N_t))
        indices_imag = torch.randint(0, 2, (batch_size, N_t))
        symbols_real = constellation[indices_real]
        symbols_imag = constellation[indices_imag]
        symbols = torch.stack([symbols_real, symbols_imag], dim=-1).view(batch_size, 2 * N_t)
    else:
        raise NotImplementedError("Only QPSK is supported in this example")
    return symbols

# 生成MIMO信道矩阵
def generate_channel(batch_size, N_r, N_t):
    H_real = torch.randn(batch_size, 2 * N_r, 2 * N_t) * np.sqrt(0.5)
    return H_real

# 生成模拟数据
def generate_data(batch_size, N_r, N_t, SNR_dB, mod_type='QPSK'):
    # 1. 生成发送符号
    x = generate_symbols(batch_size, N_t, mod_type)  # [batch, 2*N_t]

    # 2. 生成 MIMO 信道
    H = generate_channel(batch_size, N_r, N_t)       # [batch, 2*N_r, 2*N_t]

    # 3. 计算噪声方差
    signal_power = torch.mean(x ** 2)               # 发送信号平均功率
    SNR_linear = 10 ** (SNR_dB / 10)
    noise_power = signal_power / SNR_linear

    # 4. 添加 AWGN 噪声
    noise = torch.randn(batch_size, 2 * N_r) * np.sqrt(noise_power)

    # 5. 接收信号
    y = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1) + noise  # [batch, 2*N_r]

    return x, H, y, noise_power
