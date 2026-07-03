"""
Spectral Data Processor
Handles band operations, atmospheric correction, and NDPI computation
"""
import numpy as np
from typing import Dict, List, Tuple


# Sentinel-2 Band Definitions
SENTINEL2_BANDS = {
    "B1":  {"wavelength_nm": 443,  "resolution_m": 60,  "description": "Coastal aerosol"},
    "B2":  {"wavelength_nm": 490,  "resolution_m": 10,  "description": "Blue"},
    "B3":  {"wavelength_nm": 560,  "resolution_m": 10,  "description": "Green"},
    "B4":  {"wavelength_nm": 665,  "resolution_m": 10,  "description": "Red"},
    "B5":  {"wavelength_nm": 705,  "resolution_m": 20,  "description": "Red Edge 1"},
    "B6":  {"wavelength_nm": 740,  "resolution_m": 20,  "description": "Red Edge 2"},
    "B7":  {"wavelength_nm": 783,  "resolution_m": 20,  "description": "Red Edge 3"},
    "B8":  {"wavelength_nm": 842,  "resolution_m": 10,  "description": "NIR"},
    "B8A": {"wavelength_nm": 865,  "resolution_m": 20,  "description": "Narrow NIR"},
    "B9":  {"wavelength_nm": 945,  "resolution_m": 60,  "description": "Water vapor"},
    "B11": {"wavelength_nm": 1610, "resolution_m": 20,  "description": "SWIR 1"},
    "B12": {"wavelength_nm": 2190, "resolution_m": 20,  "description": "SWIR 2"},
}


class SpectralProcessor:
    def __init__(self):
        self.band_order = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12"]

    def stack_bands(self, bands: Dict) -> np.ndarray:
        """Stack band dict into ordered [12, H, W] array"""
        stacked = []
        for band in self.band_order:
            if band in bands:
                arr = np.array(bands[band], dtype=np.float32)
            else:
                arr = np.zeros((32, 32), dtype=np.float32)
            stacked.append(arr)
        return np.stack(stacked, axis=0)

    def atmospheric_correction(self, band_stack: np.ndarray) -> np.ndarray:
        """
        Simplified DOS (Dark Object Subtraction) correction
        Production: use Py6S or Sen2Cor
        
        ρ_surface(λ) = (ρ_TOA(λ) - ρ_path(λ)) / T(λ)
        where T(λ) = atmospheric transmittance
        """
        corrected = band_stack.copy()
        for i in range(len(self.band_order)):
            dark_pixel = np.percentile(band_stack[i], 1)
            corrected[i] = np.maximum(0, band_stack[i] - dark_pixel)
            # Apply approximate Rayleigh scattering correction
            rayleigh = [0.025, 0.010, 0.005, 0.003, 0.002, 0.001, 0.001,
                        0.001, 0.001, 0.000, 0.000, 0.000][i]
            corrected[i] = np.maximum(0, corrected[i] - rayleigh)
        return corrected

    def compute_ndpi(self, band_stack: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Plastic Index
        NDPI = (SWIR1 - NIR) / (SWIR1 + NIR)
        Uses B11 (SWIR1, 1610nm) and B8 (NIR, 842nm)
        
        Plastic signature: NDPI > 0.2 (synthetic polymers reflect SWIR)
        Algae/water: NDPI < 0.1
        """
        swir1 = band_stack[10]  # B11
        nir   = band_stack[7]   # B8
        ndpi = (swir1 - nir) / (swir1 + nir + 1e-8)
        return np.clip(ndpi, -1, 1)

    def compute_fai(self, band_stack: np.ndarray) -> np.ndarray:
        """
        Floating Algae Index (to separate algae from plastic)
        FAI = B8 - [B4 + (B11 - B4) * (842 - 665) / (1610 - 665)]
        """
        b4  = band_stack[3]
        b8  = band_stack[7]
        b11 = band_stack[10]
        fai = b8 - (b4 + (b11 - b4) * (842 - 665) / (1610 - 665))
        return fai

    def compute_spectral_angle(self, vec: np.ndarray, reference: np.ndarray) -> float:
        """
        Spectral Angle Mapper (SAM)
        θ = arccos(x·r / (|x||r|))
        Smaller angle = more similar spectrum
        """
        dot = np.dot(vec, reference)
        norms = np.linalg.norm(vec) * np.linalg.norm(reference)
        cos_theta = np.clip(dot / (norms + 1e-10), -1, 1)
        return float(np.arccos(cos_theta))

    def extract_clusters(self, masks, confidences, lat_range, lon_range, res_m=10) -> List[dict]:
        """Extract connected components from binary mask"""
        from datetime import datetime
        clusters = []
        h, w = masks.shape

        # Simple connected region extraction (production: use scipy.ndimage.label)
        visited = np.zeros_like(masks, dtype=bool)
        cluster_id = 0

        for i in range(h):
            for j in range(w):
                if masks[i, j] > 0 and not visited[i, j]:
                    region = self._flood_fill(masks, i, j, visited)
                    if len(region) < 3:
                        continue
                    rows = [r for r, _ in region]
                    cols = [c for _, c in region]
                    cy = np.mean(rows) / h
                    cx = np.mean(cols) / w

                    lat_c = lat_range[0] + cy * (lat_range[1] - lat_range[0])
                    lon_c = lon_range[0] + cx * (lon_range[1] - lon_range[0])

                    area = len(region) * res_m ** 2
                    conf = float(np.mean([confidences[r, c] for r, c in region]))

                    clusters.append({
                        "id": f"C{cluster_id:03d}",
                        "centroid_lat": round(lat_c, 5),
                        "centroid_lon": round(lon_c, 5),
                        "area_m2": round(area, 1),
                        "confidence": round(conf, 3),
                        "bbox": [
                            round(lat_range[0] + (min(rows)/h) * (lat_range[1] - lat_range[0]), 5),
                            round(lon_range[0] + (min(cols)/w) * (lon_range[1] - lon_range[0]), 5),
                            round(lat_range[0] + (max(rows)/h) * (lat_range[1] - lat_range[0]), 5),
                            round(lon_range[0] + (max(cols)/w) * (lon_range[1] - lon_range[0]), 5),
                        ],
                    })
                    cluster_id += 1
        return clusters

    def _flood_fill(self, mask, r, c, visited):
        stack = [(r, c)]
        region = []
        h, w = mask.shape
        while stack:
            y, x = stack.pop()
            if y < 0 or y >= h or x < 0 or x >= w:
                continue
            if visited[y, x] or mask[y, x] == 0:
                continue
            visited[y, x] = True
            region.append((y, x))
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                stack.append((y+dy, x+dx))
        return region
