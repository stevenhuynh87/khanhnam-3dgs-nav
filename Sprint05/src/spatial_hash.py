# -*- coding: utf-8 -*-
"""
spatial_hash.py
Sprint S05: Cấu trúc bảng băm không gian 2D (Uniform 2D Spatial Hash Grid) cho truy vấn
O(1) cục bộ các hạt Gaussian lân cận trong bán kính R (thay cho quét tuyến tính O(N)).
"""

import math
from typing import Dict, List, Tuple
import numpy as np


class SpatialHash2D:
    """Bảng băm không gian 2D đồng đều cho tập điểm/ellipsoid 3DGS."""

    def __init__(self, centers_xy: np.ndarray, cell_size: float = 0.50):
        self.centers_xy = np.asarray(centers_xy, dtype=np.float64)
        self.cell_size = float(cell_size)
        self.inv_cell = 1.0 / self.cell_size
        self._buckets: Dict[Tuple[int, int], np.ndarray] = {}
        self._build()

    def _build(self) -> None:
        n = len(self.centers_xy)
        if n == 0:
            return
        ix = np.floor(self.centers_xy[:, 0] * self.inv_cell).astype(np.int32)
        iy = np.floor(self.centers_xy[:, 1] * self.inv_cell).astype(np.int32)

        # Gom nhóm theo (ix, iy) bằng sắp xếp khóa 64-bit (vector hóa, nhanh trên hàng chục nghìn hạt)
        keys = (ix.astype(np.int64) << 32) | (iy.astype(np.int64) & 0xFFFFFFFF)
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        ix_s = ix[order]
        iy_s = iy[order]

        uniq = np.flatnonzero(np.concatenate(([True], keys_s[1:] != keys_s[:-1])))
        ends = np.concatenate((uniq[1:], [n]))
        for s, e in zip(uniq, ends):
            self._buckets[(int(ix_s[s]), int(iy_s[s]))] = order[s:e].astype(np.int32)

    @property
    def num_cells(self) -> int:
        return len(self._buckets)

    def query_radius(self, x: float, y: float, radius: float) -> np.ndarray:
        """
        Trả về chỉ số toàn bộ các hạt Gaussian có tâm nằm trong bán kính `radius` quanh (x, y).
        Đảm bảo recall 100% so với quét tuyến tính O(N).
        """
        r = float(radius)
        cx0 = int(math.floor((x - r) * self.inv_cell))
        cx1 = int(math.floor((x + r) * self.inv_cell))
        cy0 = int(math.floor((y - r) * self.inv_cell))
        cy1 = int(math.floor((y + r) * self.inv_cell))

        chunks: List[np.ndarray] = []
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                arr = self._buckets.get((cx, cy))
                if arr is not None:
                    chunks.append(arr)

        if not chunks:
            return np.empty(0, dtype=np.int32)

        cand = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        dx = self.centers_xy[cand, 0] - x
        dy = self.centers_xy[cand, 1] - y
        mask = (dx * dx + dy * dy) <= (r * r)
        return cand[mask]

    def query_topk_within_radius(self, x: float, y: float, radius: float, top_k: int = 32) -> np.ndarray:
        """Trả về tối đa `top_k` hạt gần nhất trong bán kính `radius`."""
        cand = self.query_radius(x, y, radius)
        if len(cand) <= top_k:
            return cand
        dx = self.centers_xy[cand, 0] - x
        dy = self.centers_xy[cand, 1] - y
        d2 = dx * dx + dy * dy
        part = np.argpartition(d2, top_k)[:top_k]
        return cand[part]
