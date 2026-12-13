#!/usr/bin/env python3
"""ATE of a TUM trajectory against NCLT ground truth (groundtruth_<date>.csv: utime,x,y,z,roll,pitch,yaw).
Usage: eval_nclt.py <est_tum.txt> <groundtruth.csv> [label]
Associates each estimated pose with the nearest ground-truth sample (|dt| <= 0.05 s), aligns positions with
SE(3) Umeyama (no scale) and prints translation RMSE / mean / max, trajectory length and pose counts.
The last line is machine readable: ATE=<rmse> POSES=<n> MATCHED=<m>."""
import sys

import numpy as np


def umeyama(X, Y):  # R, t minimising |R X + t - Y|
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((Y - my).T @ (X - mx))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, my - R @ mx


def main():
    est = np.loadtxt(sys.argv[1], ndmin=2)
    label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[1]
    g = np.genfromtxt(sys.argv[2], delimiter=',')
    g = g[np.all(np.isfinite(g), axis=1)]
    gt_t = g[:, 0] * 1e-6
    g = g[(gt_t >= est[0, 0] - 1) & (gt_t <= est[-1, 0] + 1)]
    gt_t = g[:, 0] * 1e-6
    idx = np.clip(np.searchsorted(gt_t, est[:, 0]), 1, len(gt_t) - 1)
    idx = np.where(np.abs(gt_t[idx - 1] - est[:, 0]) < np.abs(gt_t[idx] - est[:, 0]), idx - 1, idx)
    ok = np.abs(gt_t[idx] - est[:, 0]) <= 0.05
    pe, pg = est[ok, 1:4], g[idx[ok], 1:4]
    R, t = umeyama(pe, pg)
    err = np.linalg.norm(pe @ R.T + t - pg, axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    length = float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum())
    print('[eval] %s: %d poses, %d matched to ground truth, %.1f s, gt length %.1f m'
          % (label, len(est), int(ok.sum()), est[-1, 0] - est[0, 0], length))
    print('[eval] %s: ATE (SE3-aligned) RMSE %.3f m, mean %.3f m, max %.3f m'
          % (label, rmse, float(err.mean()), float(err.max())))
    print('ATE=%.4f POSES=%d MATCHED=%d' % (rmse, len(est), int(ok.sum())))


if __name__ == '__main__':
    main()
