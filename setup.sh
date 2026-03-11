#!/bin/bash

# ============================================================
#  setup.sh — One-Click Environment Setup
#  SAR-to-EO Image Translation using Stable Diffusion + ControlNet
# ============================================================
#  Usage (Kaggle notebook cell):
#    !bash setup.sh
#
#  Usage (local Linux / macOS / WSL2):
#    chmod +x setup.sh
#    ./setup.sh
# ============================================================

set -e  # Exit immediately on any error

# ─── Colors ──────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# ─── Banner ──────────────────────────────────────────────────
echo ""
echo -e "${CYAN}${BOLD}"
echo "  ╔══════════════════════════════════════════════════╗"
echo "  ║      SAR-to-EO Diffusion — Environment Setup     ║"
echo "  ║   Stable Diffusion v1.5 + ControlNet (SpaceNet)  ║"
echo "  ╚══════════════════════════════════════════════════╝"
echo -e "${NC}"

# ─── Helpers ─────────────────────────────────────────────────
TOTAL_STEPS=5

print_step() {
    echo -e "\n${BLUE}${BOLD}[$1/$TOTAL_STEPS] $2${NC}"
}
print_success() { echo -e "${GREEN}  [OK] $1${NC}"; }
print_warning()  { echo -e "${YELLOW}  [WARN] $1${NC}"; }
print_error()    { echo -e "${RED}  [ERROR] $1${NC}"; exit 1; }

# ─── Step 1: Check Python ────────────────────────────────────
print_step 1 "Checking Python version..."

if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.9+ from https://python.org"
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")

if python3 -c "import sys; exit(0 if sys.version_info >= (3,9) else 1)"; then
    print_success "Python $PYTHON_VERSION detected (required: 3.9+)"
else
    print_error "Python $PYTHON_VERSION detected, but Python 3.9+ is required."
fi

# ─── Step 2: Upgrade pip ─────────────────────────────────────
print_step 2 "Upgrading pip..."
pip install --upgrade pip --quiet
print_success "pip upgraded"

# ─── Step 3: Install Dependencies ────────────────────────────
print_step 3 "Installing SAR-to-EO dependencies..."

pip install -U -q \
    torch torchvision torchaudio \
    "torchmetrics[image]" \
    diffusers \
    transformers \
    accelerate \
    bitsandbytes \
    safetensors \
    peft \
    opencv-python-headless \
    rasterio \
    array-api-compat \
    "numpy<2.0" \
    scipy \
    scikit-learn \
    tqdm \
    matplotlib \
    pillow

print_success "All dependencies installed"

# ─── Step 4: Create Output Directories ───────────────────────
print_step 4 "Creating output directories..."

DIRS=(
    "configs"
    "src"
    "scripts"
)

# ── Kaggle working dir (only on Kaggle) ──
if [ -d "/kaggle/working" ]; then
    mkdir -p /kaggle/working/output_model
    mkdir -p /kaggle/working/batch_outputs
    print_success "Kaggle output dirs created: /kaggle/working/output_model, /kaggle/working/batch_outputs"
else
    # Local run — create relative output dirs
    mkdir -p output_model
    mkdir -p batch_outputs
    print_success "Local output dirs created: ./output_model, ./batch_outputs"
fi

for dir in "${DIRS[@]}"; do
    mkdir -p "$dir"
done

# ─── Step 5: Validate Install ────────────────────────────────
print_step 5 "Validating installation..."

python3 -c "
import torch, diffusers, transformers, accelerate, rasterio, torchmetrics
print('  torch       :', torch.__version__)
print('  diffusers   :', diffusers.__version__)
print('  transformers:', transformers.__version__)
print('  accelerate  :', accelerate.__version__)
print('  rasterio    :', rasterio.__version__)
print('  CUDA        :', 'available ✅' if torch.cuda.is_available() else 'NOT FOUND ⚠️ (CPU only)')
if torch.cuda.is_available():
    print('  GPU         :', torch.cuda.get_device_name(0))
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f'  VRAM        : {vram:.1f} GB')
"

print_success "All imports verified"

# ─── Done! ───────────────────────────────────────────────────
echo ""
echo -e "${GREEN}${BOLD}════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}${BOLD}  Setup complete!                                     ${NC}"
echo -e "${GREEN}${BOLD}════════════════════════════════════════════════════${NC}"
echo ""
echo -e "${BOLD}Next steps:${NC}"
echo -e "  1. Edit ${YELLOW}configs/config.py${NC} — set your data_root and model_id paths"
echo -e "  2. Train  : ${YELLOW}python scripts/run_train.py${NC}"
echo -e "  3. Infer  : ${YELLOW}python scripts/run_inference.py --num_images 8${NC}"
echo -e "  4. Help   : ${YELLOW}python scripts/run_train.py --help${NC}"
echo ""
