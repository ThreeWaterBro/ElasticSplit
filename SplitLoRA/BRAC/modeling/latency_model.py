# modeling/latency_model.py
from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
from sim.calibration import CalibrationConstants, CALIBRATION


@dataclass
class LatencyBreakdown:
    client_fp:   List[float]
    uplink:      List[float]
    server_af:   float
    server_fp:   float
    server_bp:   float
    client_bp:   List[float]
    lora_upload: List[float]

    @property
    def t_local(self) -> float:
        fp_up = [f + u for f, u in zip(self.client_fp, self.uplink)]
        return (max(fp_up) + self.server_af + self.server_fp
                + self.server_bp + max(self.client_bp))


class LatencyModel:
    """延迟模型 - 重量档假设下的仿真。
    当 p, a 提供时用 OFDMA 信道容量公式计算 uplink；否则退化为固定带宽。
    """
    def __init__(self, calib=CALIBRATION,
                 client_tflops: Optional[List[float]] = None,
                 bandwidth_up_mbps: Optional[List[float]] = None,
                 bandwidth_down_mbps: Optional[List[float]] = None,
                 n_subchannels: int = 64,
                 subchannel_bw_mhz: float = 1.0):
        self.calib = calib
        self.client_tflops = client_tflops or [2.0] * 5
        self.bw_up = bandwidth_up_mbps or [450.0] * 5
        self.bw_down = bandwidth_down_mbps or [500.0] * 5
        self.K = n_subchannels
        self.sub_bw = subchannel_bw_mhz * 1e6  # Hz

    def client_fp_time(self, client_n: int, mu_n: int, R_n: Dict[str, int]) -> float:
        base = mu_n * self.calib.per_layer_flops
        lora = sum(R_n.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                    for l in range(mu_n) for m in ["q","k","v","o"])
        return (base + lora) / (self.client_tflops[client_n] * 1e12)

    def _uplink_time_fixed(self, client_n: int) -> float:
        """无 (p,a) 时的退化：固定带宽下的传输时间。"""
        bytes_ = self.calib.activation_bytes_per_layer
        return bytes_ * 8 / (self.bw_up[client_n] * 1e6)

    def _uplink_time_ofdma(self, client_n: int, p: np.ndarray, a: np.ndarray) -> float:
        """OFDMA 信道容量公式：
        R_n = Σ_k a[n,k] * B_sub * log2(1 + p[n,k] * G[n,k] / noise)
        G 信道增益由 bw_up 的比例隐式表示（简化）。
        """
        # 简化的信道增益：上行带宽越高增益越大
        noise = 1e-6  # 归一化
        G = self.bw_up[client_n] / 500.0  # 相对增益
        rate_bps = 0.0
        for k in range(self.K):
            if a[client_n, k] > 0.5:
                snr = p[client_n, k] * G / noise
                rate_bps += self.sub_bw * np.log2(1 + snr)
        # 防零
        rate_bps = max(rate_bps, 1e6)
        bytes_ = self.calib.activation_bytes_per_layer
        return bytes_ * 8 / rate_bps

    def server_additional_forward_time(self, mu_list: List[int],
                                         R_server: Dict[str,int]) -> float:
        mu_max = max(mu_list)
        total_flops = 0.0
        for mu_n in mu_list:
            gap = mu_max - mu_n
            if gap <= 0: continue
            base = gap * self.calib.per_layer_flops
            lora = sum(R_server.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                       for l in range(mu_n, mu_max) for m in ["q","k","v","o"])
            total_flops += base + lora
        return total_flops / (self.calib.server_tflops * 1e12)

    def compute(self, mu: List[int],
                R_client: List[Dict[str, int]],
                R_server: Dict[str, int],
                p: Optional[np.ndarray] = None,
                a: Optional[np.ndarray] = None,
                L: int = 12) -> LatencyBreakdown:
        N = len(mu)
        client_fp = [self.client_fp_time(n, mu[n], R_client[n]) for n in range(N)]

        if p is not None and a is not None:
            uplink = [self._uplink_time_ofdma(n, p, a) for n in range(N)]
        else:
            uplink = [self._uplink_time_fixed(n) for n in range(N)]

        server_af = self.server_additional_forward_time(mu, R_server)

        mu_max = max(mu)
        server_layers = L - mu_max
        server_flops = server_layers * self.calib.per_layer_flops
        server_lora = sum(R_server.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                           for l in range(mu_max, L) for m in ["q","k","v","o"])
        server_fp = (server_flops + server_lora) / (self.calib.server_tflops * 1e12)
        server_bp = server_fp * 2.0

        client_bp = [fp * 2.0 for fp in client_fp]

        lora_upload = []
        for n in range(N):
            bytes_n = sum(R_client[n].get(f"layer{l}_{m}", 0)
                          * self.calib.lora_adapter_bytes_per_rank
                          for l in range(mu[n]) for m in ["q","k","v","o"])
            lora_upload.append(bytes_n * 8 / (self.bw_up[n] * 1e6))

        return LatencyBreakdown(client_fp, uplink, server_af, server_fp,
                                 server_bp, client_bp, lora_upload)

    def t_total(self, bd: LatencyBreakdown, e_bar: float) -> float:
        """式 3-10。返回分钟。"""
        I = self.calib.local_steps_per_round
        seconds = e_bar * (I * bd.t_local + max(bd.lora_upload))
        return seconds / 60.0
