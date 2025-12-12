import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from data_generation import *
from detector import *
from train_validate import *

# 参数设置
N_t = 16 # 发射天线数
N_r = 16  # 接收天线数
SNR_dB = 6
num_layers = 6
batch_size = 516
num_epochs = 100
learning_rate = 0.0005
num_train = 10000
num_val = 2000
mod_type = 'QPSK'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 主函数
def main():
    # 创建模型
    model = OAMPNet(num_layers, N_t, N_r).to(device)

    print("开始训练...")
    train_losses, val_losses = train_model(model, num_epochs, learning_rate, batch_size, N_r, N_t, SNR_dB)

    print("开始完整性能测试...")
    # 使用正确的函数名
    oampnet_ser, oampnet_ber = validate_model_complete(model, 50000, N_r, N_t, SNR_dB)
    oamp_ser, oamp_ber,mmse_ser, mmse_ber, zf_ser, zf_ber = validate_traditional_detectors_complete(50000, N_r, N_t, SNR_dB)

    print("=== 性能对比 ===")
    print(f"OAMP-Net:  SER = {oampnet_ser:.6f}, BER = {oampnet_ber:.6f}")
    print(f"OAMP:  SER = {oamp_ser:.6f}, BER = {oamp_ber:.6f}")
    print(f"MMSE:      SER = {mmse_ser:.6f}, BER = {mmse_ber:.6f}")
    print(f"ZF:        SER = {zf_ser:.6f}, BER = {zf_ber:.6f}")

    # 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig('training_curve.png')
    plt.show()

    print("测试不同SNR下的完整性能...")
    snrs = np.arange(0, 15, 2)  # 使用2dB步长快速测试
    oampnet_sers,oampnet_bers,oamp_sers, oamp_bers = [], [],[],[]
    mmse_sers, mmse_bers = [], []
    zf_sers, zf_bers = [], []

    for snr in snrs:
        oampnet_ser, oampnet_ber = validate_model_complete(model, 50000, N_r, N_t, snr)
        oamp_ser, oamp_ber, mmse_ser, mmse_ber, zf_ser, zf_ber = validate_traditional_detectors_complete(50000, N_r, N_t, snr)

        oampnet_sers.append(oampnet_ser)
        oampnet_bers.append(oampnet_ber)
        oamp_sers.append(oamp_ser)
        oamp_bers.append(oamp_ber)
        mmse_sers.append(mmse_ser)
        mmse_bers.append(mmse_ber)
        zf_sers.append(zf_ser)
        zf_bers.append(zf_ber)

        print(f"SNR: {snr:2d} dB | OAMP: SER={oamp_ser:.4f}, BER={oamp_ber:.4f}")

    # 绘制完整的性能对比图
    plt.figure(figsize=(12, 10))

    plt.subplot(2, 1, 1)
    plt.semilogy(snrs, oampnet_sers, 'o-', label='OAMP-Net', linewidth=2, markersize=6)
    plt.semilogy(snrs, oamp_sers, 'd-', label='OAMP (traditional)', linewidth=2, markersize=6)
    plt.semilogy(snrs, mmse_sers, 's-', label='MMSE', linewidth=2, markersize=6)
    plt.semilogy(snrs, zf_sers, '^-', label='ZF', linewidth=2, markersize=6)
    plt.xlabel('SNR (dB)')
    plt.ylabel('SER')
    plt.title('Symbol Error Rate Comparison')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()


    plt.tight_layout()
    plt.savefig('complete_performance_comparison.png', dpi=300)
    plt.show()

    # 验证BER ≈ SER/2的理论关系
    print("\n=== BER/SER关系验证 ===")
    for i, snr in enumerate(snrs):
        theoretical_ber = oamp_sers[i] / 2  # QPSK理论关系
        print(f"SNR {snr:2d} dB: SER={oamp_sers[i]:.4f}, BER={oamp_bers[i]:.4f}, SER/2={theoretical_ber:.4f}")


if __name__ == "__main__":
    main()