"""
Multi-Spectral Segmentation API
Detects microplastic clusters using NIR/SWIR bands
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
from models.segmentation_model import SpectralSegmentationModel
from processors.spectral_processor import SpectralProcessor

router = APIRouter()
model = SpectralSegmentationModel()
processor = SpectralProcessor()


class SegmentationRequest(BaseModel):
    scene_id: str
    bands: dict  # {"B4": [...], "B8": [...], "B11": [...], "B12": [...]}
    latitude_range: tuple
    longitude_range: tuple
    resolution_m: Optional[int] = 10


class SegmentationResult(BaseModel):
    scene_id: str
    clusters: List[dict]  # [{id, centroid_lat, centroid_lon, area_m2, confidence, bbox}]
    ndpi_map: List[List[float]]  # Normalized Difference Plastic Index
    iou_score: Optional[float]
    total_area_m2: float
    processing_time_ms: float


@router.post("/detect", response_model=SegmentationResult)
async def detect_plastic_clusters(request: SegmentationRequest):
    """
    Runs multi-spectral segmentation using:
    - NDPI = (SWIR1 - NIR) / (SWIR1 + NIR)
    - U-Net++ with spectral attention on 12-band input
    - Focal + Dice hybrid loss
    """
    import time
    start = time.time()

    try:
        # Stack spectral bands
        band_stack = processor.stack_bands(request.bands)

        # Atmospheric correction (6S model simplified)
        corrected = processor.atmospheric_correction(band_stack)

        # Compute NDPI
        ndpi = processor.compute_ndpi(corrected)

        # Run segmentation
        masks, confidences = model.predict(corrected, ndpi)

        # Extract cluster polygons
        clusters = processor.extract_clusters(
            masks, confidences,
            request.latitude_range,
            request.longitude_range,
            request.resolution_m
        )

        elapsed = (time.time() - start) * 1000

        return SegmentationResult(
            scene_id=request.scene_id,
            clusters=clusters,
            ndpi_map=ndpi.tolist() if hasattr(ndpi, 'tolist') else ndpi,
            total_area_m2=sum(c["area_m2"] for c in clusters),
            processing_time_ms=elapsed
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/demo/{scene_id}")
async def get_demo_segmentation(scene_id: str):
    """Returns simulated segmentation results for demo/hackathon mode"""
    np.random.seed(42)
    clusters = []
    for i in range(np.random.randint(3, 8)):
        lat = 13.08 + np.random.uniform(-0.5, 0.5)
        lon = 80.27 + np.random.uniform(-0.5, 0.5)
        clusters.append({
            "id": f"cluster_{i:03d}",
            "centroid_lat": round(lat, 5),
            "centroid_lon": round(lon, 5),
            "area_m2": round(np.random.exponential(5000), 2),
            "confidence": round(np.random.uniform(0.72, 0.97), 3),
            "bbox": [lat - 0.01, lon - 0.01, lat + 0.01, lon + 0.01],
            "polymer_hint": np.random.choice(["PET", "HDPE", "PP", "PS", "Unknown"]),
        })

    rows = 32
    ndpi_map = [[round(np.random.beta(1.5, 5), 4) for _ in range(rows)] for _ in range(rows)]

    return {
        "scene_id": scene_id,
        "clusters": clusters,
        "ndpi_map": ndpi_map,
        "total_area_m2": sum(c["area_m2"] for c in clusters),
        "iou_score": round(np.random.uniform(0.74, 0.89), 3),
        "processing_time_ms": round(np.random.uniform(1200, 3400), 1),
    }
