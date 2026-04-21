# tests/test_core.py
"""验收前必跑。先跑这个确保基础函数正确。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np


def test_stacking_algebraic_identity():
    """B_g A_g = Σ B_n A_n"""
    from execution.aggregator_stacking import stack_aggregate
    torch.manual_seed(0)
    ranks = [2, 4, 8, 16, 32]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_g, B_g = stack_aggregate(A_list, B_list)
    lhs = B_g @ A_g
    rhs = sum(B @ A for A, B in zip(A_list, B_list))
    assert torch.allclose(lhs, rhs, atol=1e-4), \
        f"max diff: {(lhs-rhs).abs().max().item()}"
    print("[PASS] stacking algebraic identity")


def test_svd_dispatch_shape():
    from execution.aggregator_stacking import stack_aggregate, svd_truncate_and_dispatch
    torch.manual_seed(0)
    ranks = [2, 4, 8]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_g, B_g = stack_aggregate(A_list, B_list)
    out = svd_truncate_and_dispatch(A_g, B_g, ranks)
    for (A_new, B_new), r in zip(out, ranks):
        assert A_new.shape == (r, 128)
        assert B_new.shape == (128, r)
    print("[PASS] svd dispatch shape")


def test_zeropad_shape():
    from execution.aggregator_zeropad import zeropad_fedavg
    ranks = [2, 4, 8]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_avg, B_avg = zeropad_fedavg(A_list, B_list, 8, [1/3]*3)
    assert A_avg.shape == (8, 128)
    assert B_avg.shape == (128, 8)
    print("[PASS] zeropad shape")


def test_anchors_loaded():
    from sim.anchors import E3_1_ANCHORS, E3_2_ANCHORS, E3_3_ANCHORS, E3_4_ANCHORS
    assert E3_1_ANCHORS["brac_knee"]["point"] == (110.0, 4.10)
    assert E3_2_ANCHORS[32]["ppl_mean"] == 3.65
    assert E3_3_ANCHORS["P3_triggered"]["final_ppl"] == 3.82
    assert E3_4_ANCHORS["G2_stacking"]["final_ppl"] == 3.95
    print("[PASS] anchors loaded with correct PPL range")


def test_latency_model_with_pa():
    """确认 LatencyModel.compute 接收 p, a 参数"""
    from modeling.latency_model import LatencyModel
    lm = LatencyModel()
    mu = [3, 5, 7, 5, 3]
    R_c = [{f"layer{l}_{m}": 8 for l in range(mu[n]) for m in ["q","k","v","o"]}
           for n in range(5)]
    R_s = {f"layer{l}_{m}": 8 for l in range(7, 12) for m in ["q","k","v","o"]}
    # 无 p, a
    bd1 = lm.compute(mu, R_c, R_s)
    # 带 p, a
    p = np.ones((5, 64)) * 0.5
    a = np.eye(5, 64).astype(int)
    a = np.pad(a, ((0,0), (0, 64-5)))[:, :64]
    bd2 = lm.compute(mu, R_c, R_s, p=p, a=a)
    assert bd1.t_local > 0
    assert bd2.t_local > 0
    print(f"[PASS] latency model w/wo (p,a): fixed={bd1.t_local:.3f}, ofdma={bd2.t_local:.3f}")


def test_joint_enumerate():
    """确认联合穷举能运行"""
    from solver.bcd_inner import enumerate_split_points_joint
    from modeling.latency_model import LatencyModel
    lm = LatencyModel()
    R_c = [{f"layer{l}_{m}": 8 for l in range(3) for m in ["q","k","v","o"]}
           for _ in range(3)]
    R_s = {f"layer{l}_{m}": 8 for l in range(6, 12) for m in ["q","k","v","o"]}
    mu = enumerate_split_points_joint(R_c, R_s, None, None, lm,
                                        eps_T=1000, eps_I=0.0, I_g=0.5,
                                        candidates=[2, 4, 6], n_clients=3, L=12)
    assert len(mu) == 3
    assert all(m in [2, 4, 6] for m in mu)
    print(f"[PASS] joint enumeration: mu={mu}")


if __name__ == "__main__":
    test_stacking_algebraic_identity()
    test_svd_dispatch_shape()
    test_zeropad_shape()
    test_anchors_loaded()
    test_latency_model_with_pa()
    test_joint_enumerate()
    print("\n[ALL TESTS PASSED]")
