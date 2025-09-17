# Setup for local environment
import os
import sys
import subprocess

# Install required packages (uncomment if needed)
# !pip install transformer_lens
# !pip install plotly  
# !pip install jaxtyping
# !pip install einops
# !pip install protobuf==3.20.*
# !pip install git+https://github.com/callummcdougall/CircuitsVis.git#subdirectory=python

# Download required files if they don't exist
if not os.path.exists("path_patching.py"):
    print("Downloading required files...")
    import urllib.request
    import zipfile
    
    # Download the zip file
    url = "https://github.com/callummcdougall/path_patching/archive/refs/heads/main.zip"
    urllib.request.urlretrieve(url, "main.zip")
    
    # Extract specific files
    with zipfile.ZipFile("main.zip", 'r') as zip_ref:
        zip_ref.extract("path_patching-main/ioi_dataset.py", ".")
        zip_ref.extract("path_patching-main/path_patching.py", ".")
    
    # Move files to current directory
    os.rename("path_patching-main/ioi_dataset.py", "ioi_dataset.py")
    os.rename("path_patching-main/path_patching.py", "path_patching.py")
    
    # Clean up
    os.remove("main.zip")
    os.rmdir("path_patching-main")
    print("Files downloaded successfully!")

# Set up autoreload for development
import os; os.environ["ACCELERATE_DISABLE_RICH"] = "1"
from IPython import get_ipython
ipython = get_ipython()
if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")

import torch as t
from torch import Tensor
# Use tqdm.notebook in Jupyter, fallback to regular tqdm otherwise
try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm
from jaxtyping import Float, Int, Bool
from typing import List, Optional, Callable, Tuple, Dict, Literal, Set, Union
from rich import print as rprint
from transformer_lens import utils, HookedTransformer, ActivationCache
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from functools import partial
import re

t.set_grad_enabled(False)

from ioi_dataset import NAMES, IOIDataset
from path_patching import Node, IterNode, path_patch, act_patch

device = t.device("cuda") if t.cuda.is_available() else t.device("cpu")

update_layout_set = {
    "xaxis_range", "yaxis_range", "hovermode", "xaxis_title", "yaxis_title", "colorbar", "colorscale", "coloraxis", "title_x", "bargap", "bargroupgap", "xaxis_tickformat",
    "yaxis_tickformat", "title_y", "legend_title_text", "xaxis_showgrid", "xaxis_gridwidth", "xaxis_gridcolor", "yaxis_showgrid", "yaxis_gridwidth", "yaxis_gridcolor",
    "showlegend", "xaxis_tickmode", "yaxis_tickmode", "xaxis_tickangle", "yaxis_tickangle", "margin", "xaxis_visible", "yaxis_visible", "bargap", "bargroupgap"
}

def imshow(tensor, renderer=None, **kwargs):
    kwargs_post = {k: v for k, v in kwargs.items() if k in update_layout_set}
    kwargs_pre = {k: v for k, v in kwargs.items() if k not in update_layout_set}
    facet_labels = kwargs_pre.pop("facet_labels", None)
    border = kwargs_pre.pop("border", False)
    if "color_continuous_scale" not in kwargs_pre:
        kwargs_pre["color_continuous_scale"] = "RdBu"
    if "margin" in kwargs_post and isinstance(kwargs_post["margin"], int):
        kwargs_post["margin"] = dict.fromkeys(list("tblr"), kwargs_post["margin"])
    fig = px.imshow(utils.to_numpy(tensor), color_continuous_midpoint=0.0, **kwargs_pre)
    if facet_labels:
        for i, label in enumerate(facet_labels):
            fig.layout.annotations[i]['text'] = label
    if border:
        fig.update_xaxes(showline=True, linewidth=1, linecolor='black', mirror=True)
        fig.update_yaxes(showline=True, linewidth=1, linecolor='black', mirror=True)
    # things like `xaxis_tickmode` should be applied to all subplots. This is super janky lol but I'm under time pressure
    for setting in ["tickangle"]:
      if f"xaxis_{setting}" in kwargs_post:
          i = 2
          while f"xaxis{i}" in fig["layout"]:
            kwargs_post[f"xaxis{i}_{setting}"] = kwargs_post[f"xaxis_{setting}"]
            i += 1
    fig.update_layout(**kwargs_post)
    fig.show(renderer=renderer)

def hist(tensor, renderer=None, **kwargs):
    kwargs_post = {k: v for k, v in kwargs.items() if k in update_layout_set}
    kwargs_pre = {k: v for k, v in kwargs.items() if k not in update_layout_set}
    names = kwargs_pre.pop("names", None)
    if "barmode" not in kwargs_post:
        kwargs_post["barmode"] = "overlay"
    if "bargap" not in kwargs_post:
        kwargs_post["bargap"] = 0.0
    if "margin" in kwargs_post and isinstance(kwargs_post["margin"], int):
        kwargs_post["margin"] = dict.fromkeys(list("tblr"), kwargs_post["margin"])
    fig = px.histogram(x=tensor, **kwargs_pre).update_layout(**kwargs_post)
    if names is not None:
        for i in range(len(fig.data)):
            fig.data[i]["name"] = names[i // 2]
    fig.show(renderer)