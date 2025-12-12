import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from data_generation import *

# 参数设置
N_t = 4  # 发射天线数
N_r = 8  # 接收天线数
SNR_dB = 10
num_layers = 4
batch_size = 128
num_epochs = 100
learning_rate = 0.001
num_train = 10000
num_val = 2000
mod_type = 'QPSK'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 训练函数
def train_model(model, num_epochs, learning_rate, batch_size, N_r, N_t, SNR_dB):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        num_batches = max(1, num_train // batch_size)

        for _ in range(num_batches):
            try:
                x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
                x, H, y = x.to(device), H.to(device), y.to(device)
                noise_power = noise_power.to(device)

                optimizer.zero_grad()
                output = model(H, y, noise_power)
                loss = criterion(output, x)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
            except Exception as e:
                print(f"训练错误: {e}")
                continue

        model.eval()
        val_loss = 0
        num_val_batches = max(1, num_val // batch_size)

        with torch.no_grad():
            for _ in range(num_val_batches):
                try:
                    x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
                    x, H, y = x.to(device), H.to(device), y.to(device)
                    noise_power = noise_power.to(device)

                    output = model(H, y, noise_power)
                    loss = criterion(output, x)
                    val_loss += loss.item()
                except Exception as e:
                    print(f"验证错误: {e}")
                    continue

        if num_batches > 0:
            train_loss /= num_batches
        if num_val_batches > 0:
            val_loss /= num_val_batches

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

    return train_losses, val_losses


# 测试函数
def validate_model(model, batch_size, N_r, N_t, SNR_dB):
    model.eval()
    with torch.no_grad():
        x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
        x, H, y = x.to(device), H.to(device), y.to(device)
        noise_power = noise_power.to(device)

        output = model(H, y, noise_power)

        # 计算误符号率
        x_hard = torch.sign(x)
        output_hard = torch.sign(output)

        ser = torch.mean((x_hard != output_hard).float())

        return ser.item()


# 传统检测器测试函数
def validate_traditional_detectors(batch_size, N_r, N_t, SNR_dB):
    from detector import MMSE_Detector, ZF_Detector

    mmse_detector = MMSE_Detector(N_t, N_r)
    zf_detector = ZF_Detector(N_t, N_r)

    with torch.no_grad():
        x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
        x, H, y = x.to(device), H.to(device), y.to(device)
        noise_power = noise_power.to(device)

        # MMSE检测
        mmse_output = mmse_detector.detect(H, y, noise_power)
        mmse_hard = torch.sign(mmse_output)
        x_hard = torch.sign(x)
        mmse_ser = torch.mean((x_hard != mmse_hard).float()).item()

        # ZF检测
        zf_output = zf_detector.detect(H, y)
        zf_hard = torch.sign(zf_output)
        zf_ser = torch.mean((x_hard != zf_hard).float()).item()

        return mmse_ser, zf_ser


def validate_model_complete(model, batch_size, N_r, N_t, SNR_dB):
    """完整的OAMP-Net性能验证（包含BER计算）"""
    model.eval()
    with torch.no_grad():
        x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
        x, H, y = x.to(device), H.to(device), y.to(device)
        noise_power = noise_power.to(device)

        output = model(H, y, noise_power)

        # 计算符号错误率(SER)
        ser = calculate_ser(x, output)

        # 计算比特错误率(BER)
        ber = calculate_ber(x, output)

        return ser, ber


def validate_traditional_detectors_complete(num_samples, N_r, N_t, snr):
    from detector import OAMP_Detector, MMSE_Detector, ZF_Detector
    # 生成数据
    x, H, y, noise_power = generate_data(num_samples, N_r, N_t, snr)
    x, H, y, noise_power = x.to(device), H.to(device), y.to(device), noise_power.to(device)

    # ========= 1. 传统 OAMP ==========
    oamp_detector = OAMP_Detector(N_t, N_r, T=10)
    x_hat_oamp = oamp_detector.detect(H, y, noise_power)

    # ========= 2. MMSE ==========
    mmse_detector = MMSE_Detector(N_t, N_r)
    x_hat_mmse = mmse_detector.detect(H, y, noise_power)

    # ========= 3. ZF ==========
    zf_detector = ZF_Detector(N_t, N_r)
    x_hat_zf = zf_detector.detect(H, y)

    # -------- SER/BER 计算 --------
    oamp_ser = calculate_ser(x, x_hat_oamp)
    oamp_ber = calculate_ber(x, x_hat_oamp)

    mmse_ser = calculate_ser(x, x_hat_mmse)
    mmse_ber = calculate_ber(x, x_hat_mmse)

    zf_ser = calculate_ser(x, x_hat_zf)
    zf_ber = calculate_ber(x, x_hat_zf)

    return oamp_ser, oamp_ber, mmse_ser, mmse_ber, zf_ser, zf_ber





def calculate_ser(x_true, x_estimated):
    """
    计算符号错误率(SER)
    """
    # 将符号分离为I路和Q路 [batch_size, 2*N_t] -> [batch_size, 2, N_t]
    x_true_reshaped = x_true.view(x_true.shape[0], 2, -1)
    x_est_reshaped = x_estimated.view(x_estimated.shape[0], 2, -1)

    # 判断每个符号的I路和Q路是否都正确
    i_correct = torch.sign(x_true_reshaped[:, 0, :]) == torch.sign(x_est_reshaped[:, 0, :])
    q_correct = torch.sign(x_true_reshaped[:, 1, :]) == torch.sign(x_est_reshaped[:, 1, :])
    symbol_correct = i_correct & q_correct

    ser = 1 - torch.mean(symbol_correct.float())
    return ser.item()


def calculate_ber(x_true, x_estimated):
    """
    计算比特错误率(BER)
    """
    true_bits = qpsk_demodulate(x_true)
    estimated_bits = qpsk_demodulate(x_estimated)
    ber = torch.mean((true_bits != estimated_bits).float())
    return ber.item()


def qpsk_demodulate(symbols):
    """
    QPSK星座逆映射
    映射关系：
    +1/√2 → 0, -1/√2 → 1 (I路)
    +1/√2 → 0, -1/√2 → 1 (Q路)
    """
    batch_size, seq_len = symbols.shape
    # 分离I路和Q路 [I1, Q1, I2, Q2, ...] -> [I1, I2, ...], [Q1, Q2, ...]
    symbols_reshaped = symbols.view(batch_size, 2, -1)

    # I路比特：>0 -> 0, <0 -> 1
    i_bits = (symbols_reshaped[:, 0, :] < 0).long()
    # Q路比特：>0 -> 0, <0 -> 1
    q_bits = (symbols_reshaped[:, 1, :] < 0).long()

    # 交错合并比特: [I1, Q1, I2, Q2, ...]
    bits = torch.stack([i_bits, q_bits], dim=-1)
    bits = bits.view(batch_size, -1)

    return bits