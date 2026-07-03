# Plastic Ledger — Backend

AI-powered environmental forensic system for microplastic detection and source attribution.

## Architecture

```
plastic_ledger_backend/
├── main.py                    # FastAPI app entry point
├── requirements.txt
├── api/
│   ├── segmentation.py        # Multi-spectral segmentation endpoints
│   ├── classification.py      # Polymer type classification endpoints
│   ├── backtracking.py        # Lagrangian reverse-tracking endpoints
│   ├── degradation.py         # Age/degradation estimation endpoints
│   └── pipeline.py            # Full end-to-end orchestration
├── models/
│   └── segmentation_model.py  # U-Net++ with Spectral Attention (stub)
└── processors/
    └── spectral_processor.py  # Band ops, NDPI, atmospheric correction
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
# API available at http://localhost:8000
# Swagger UI at http://localhost:8000/docs
```

## Key Endpoints

| Endpoint | Description |
|---|---|
| `GET  /api/v1/segmentation/demo/{scene_id}` | Demo segmentation results |
| `POST /api/v1/classification/classify` | Polymer type from spectral vector |
| `POST /api/v1/backtracking/backtrack` | Source attribution via Lagrangian tracking |
| `POST /api/v1/degradation/estimate-age` | Plastic age & weathering stage |
| `POST /api/v1/pipeline/run` | Full async pipeline |
| `GET  /api/v1/pipeline/demo-results` | Pre-computed demo dashboard data |

## Physics

### NDPI (Normalized Difference Plastic Index)
```
NDPI = (B11_SWIR1 - B8_NIR) / (B11_SWIR1 + B8_NIR)
Plastic threshold: NDPI > 0.20
```

### Lagrangian Backtracking
```
x(t+dt) = x(t) - u(x,t)·dt + sqrt(2D·dt)·ξ
y(t+dt) = y(t) - v(x,t)·dt + sqrt(2D·dt)·ξ
D ≈ 100 m²/s (turbulent diffusion, Bay of Bengal)
```

### UV Degradation Model
```
CI(t) = CI_max · (1 - exp(-k_UV · t))
k_UV ≈ 0.018 /month (PET, tropical marine)
Age: t = -ln(1 - CI/CI_max) / k_UV
```

### Loss Function (Segmentation)
```
L = 0.5 · L_focal + 0.5 · L_dice
L_focal = -Σ (1-pt)^γ · log(pt),  γ=2
L_dice  = 1 - 2|P∩G| / (|P|+|G|)
```
