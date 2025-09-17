# Path Patching Demo - Local Environment Setup

This repository contains a modified version of the Path Patching demo notebook that has been adapted to run in local Jupyter environments instead of Google Colab.

## What was changed from the original Colab version?

1. **Removed Google Colab specific code**: Eliminated `google.colab` imports and Colab-specific file paths
2. **Updated package installation**: Replaced `%pip` with standard pip installation instructions
3. **Improved file downloading**: Replaced `wget` and `unzip` shell commands with Python-based file downloading using `urllib` and `zipfile`
4. **Enhanced tqdm compatibility**: Added fallback for tqdm imports to work in both Jupyter and regular Python environments
5. **Added dependency management**: Created `requirements.txt` for easy installation

## Setup Instructions

### 1. Install Dependencies

Choose one of the following options:

#### Option A: Using requirements.txt (Recommended)
```bash
pip install -r requirements.txt
```

#### Option B: Install packages individually
```bash
pip install transformer_lens plotly jaxtyping einops protobuf==3.20.*
pip install git+https://github.com/callummcdougall/CircuitsVis.git#subdirectory=python
```

#### Option C: Using conda (for PyTorch with CUDA)
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install transformer_lens plotly jaxtyping einops protobuf==3.20.*
pip install git+https://github.com/callummcdougall/CircuitsVis.git#subdirectory=python
```

### 2. Run the Notebook

1. Start Jupyter Lab or Jupyter Notebook:
   ```bash
   jupyter lab
   # or
   jupyter notebook
   ```

2. Open `path_patching_demo.ipynb`

3. Run the setup cell (cell 3) - this will automatically download the required `path_patching.py` and `ioi_dataset.py` files

4. Continue running the rest of the notebook cells

## Key Features

- **Automatic file downloading**: The notebook will automatically download required files from the GitHub repository
- **Cross-platform compatibility**: Works on Windows, macOS, and Linux
- **GPU support**: Automatically detects and uses CUDA if available
- **Development-friendly**: Includes autoreload for easier development and debugging

## System Requirements

- Python 3.7+
- Jupyter Lab or Jupyter Notebook
- At least 4GB RAM (8GB+ recommended for larger models)
- CUDA-compatible GPU (optional, but recommended for faster performance)

## Troubleshooting

### ImportError for tqdm
If you encounter import errors with tqdm, try:
```bash
pip install tqdm notebook
```

### CUDA/GPU Issues
If you're having GPU-related issues, you can force CPU usage by modifying the device selection in the notebook:
```python
device = t.device("cpu")  # Force CPU usage
```

### Memory Issues
If you run into memory issues, try reducing the batch size or dataset size in the relevant cells.

## Original Source

This notebook is based on the original Path Patching implementation by Callum McDougall. You can find the original Colab version and source code at:
- GitHub: https://github.com/callummcdougall/path_patching
- Original Colab: [Link in the original repository]

## License

This follows the same license as the original path_patching repository.
