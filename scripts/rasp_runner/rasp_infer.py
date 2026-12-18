# -*- coding: utf-8 -*-
"""RaSP 推理（Windows 适配版）：cavity + 10 ds 模型，逐位点 × 19 替换预测 ddG。"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

RUNNER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUNNER)
from cavity_model import CavityModel, DownstreamModel, ResidueEnvironment  # noqa: E402

MODEL_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\rasp\repo\papers-main\2022\ML-ddG-Blaabjerg-et-al\pretrained_models'
FREQ = r'D:\gfp_release_metadata\nonfluo_external\raw\rasp\assets\pdb_frequencies.npz'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AA = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {a: i for i, a in enumerate(AA)}
FERMI_A, FERMI_B = 3.0, 0.4


def fermi(x):
    return 1.0 / (1.0 + np.exp(-FERMI_B * (x - FERMI_A)))


def inverse_fermi(x):
    eps = 1e-12
    if x >= 1.0:
        return 40.0
    if x <= 0.0:
        return -40.0
    return (FERMI_A * FERMI_B - np.log(-1.0 + 1.0 / x + eps)) / FERMI_B


def parse_envs(npz_path):
    cf = np.load(npz_path)
    atom_coords = cf['positions']
    onehots = cf['aa_onehot']
    selector = cf['selector']
    atom_types_flat = cf['atom_types_numeric']
    chain_ids = cf['chain_ids']
    res_nums = cf['residue_numbers']
    boundaries = cf['chain_boundary_indices']
    pdb_id = os.path.basename(npz_path)[:4]
    envs = []
    for i in range(selector.shape[0]):
        sel = selector[i]
        sel_masked = sel[sel > -1]
        coords_mask = atom_coords[i, :, 0] != -99.0
        coords = atom_coords[i][coords_mask]
        atom_types = atom_types_flat[sel_masked]
        restype = onehots[i]
        chain = 'A'
        for j in range(len(chain_ids)):
            if boundaries[j] <= i < boundaries[j + 1]:
                chain = str(chain_ids[j])
                break
        envs.append(ResidueEnvironment(coords, atom_types, restype, chain, int(res_nums[i]), pdb_id))
    return envs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()

    freqs = np.load(FREQ)['frequencies'].astype(np.float64)
    nlf = -np.log(np.maximum(freqs, 1e-12))

    cavity = CavityModel(get_latent=True).to(DEVICE)
    cavity.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'cavity', 'model.pt'), map_location=DEVICE))
    cavity.eval()
    ds_models = []
    for i in range(10):
        m = DownstreamModel().to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'ds', 'ds_model_%d' % i, 'model.pt'), map_location=DEVICE))
        m.eval()
        ds_models.append(m)

    envs = parse_envs(args.npz)
    rows = []
    with torch.no_grad():
        for env in envs:
            x = np.hstack([np.reshape(env.atom_types, [-1, 1]), env.xyz_coords]).astype(np.float32)
            env_id = np.zeros((x.shape[0], 1), dtype=np.float32)
            xb = torch.tensor(np.hstack([env_id, x]), dtype=torch.float32).to(DEVICE)
            latent = cavity(xb)  # (1, 100)
            wt = AA_IDX.get(AA[np.argmax(env.restype_onehot[:20])], 0)
            wt_nlf = nlf[wt]
            for mt_a in AA:
                mt = AA_IDX[mt_a]
                if mt == wt:
                    continue
                x_ds = np.zeros(42, dtype=np.float32)
                x_ds[wt] = 1.0
                x_ds[20 + mt] = 1.0
                x_ds[40] = wt_nlf
                x_ds[41] = nlf[mt]
                xd = torch.tensor(x_ds, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                preds = [m(torch.cat((latent, xd), 1)) for m in ds_models]
                med = torch.median(torch.cat(preds, 1), 1)[0].item()
                rows.append(dict(position=env.pdb_residue_number, chain=env.chain_id,
                                 wt_aa=AA[wt], mut_aa=mt_a, ddg=inverse_fermi(med)))
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False, encoding='utf-8-sig')
    print('RASP_INFER_OK', args.out_csv, len(out), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
