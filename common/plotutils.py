"""
Visualization utilities for TensorLens relevance maps.
Supports both text (token-level) and image (patch-level) visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from typing import List, Dict, Optional, Union, Tuple
from PIL import Image


def normalize_relevance(relevance: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize relevance scores for visualization.
    
    Args:
        relevance: Raw relevance scores
        method: Normalization method:
            - "minmax": Map to [0, 1] range
            - "abs_max": Map to [0, 1] with max absolute value at extremes
            - "softmax": Apply softmax normalization
            - "signed": Map to [-1, 1] range, preserving sign (for diverging colormaps)
    
    Returns:
        Normalized relevance scores (range depends on method)
    """
    if method == "minmax":
        rel_min, rel_max = relevance.min(), relevance.max()
        if rel_max - rel_min > 1e-8:
            return (relevance - rel_min) / (rel_max - rel_min)
        return np.ones_like(relevance) * 0.5
    
    elif method == "abs_max":
        abs_max = np.abs(relevance).max()
        if abs_max > 1e-8:
            return (relevance / abs_max + 1) / 2  # Map [-1, 1] to [0, 1]
        return np.ones_like(relevance) * 0.5
    
    elif method == "signed":
        # Normalize to [-1, 1] range, preserving sign
        # This centers 0 at the middle of the colormap
        abs_max = np.abs(relevance).max()
        if abs_max > 1e-8:
            return relevance / abs_max  # Map to [-1, 1]
        return np.zeros_like(relevance)
    
    elif method == "softmax":
        exp_rel = np.exp(relevance - relevance.max())
        return exp_rel / exp_rel.sum()
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def get_colormap(style: str = "hot") -> plt.cm.ScalarMappable:
    """Get a colormap for relevance visualization."""
    colormaps = {
        "hot": "hot",
        "viridis": "viridis",
        "coolwarm": "coolwarm",
        "RdBu": "RdBu_r",
        "plasma": "plasma",
        "inferno": "inferno",
    }
    return plt.cm.get_cmap(colormaps.get(style, style))


# ============== TEXT VISUALIZATION ==============

def plot_text_relevance(
    tokens: List[str],
    relevance: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "",
    cmap: str = "hot",
    fontsize: int = 12,
    show_values: bool = False,
    normalize: str = "minmax"
) -> plt.Axes:
    """
    Plot relevance scores as colored text tokens.
    
    Args:
        tokens: List of token strings
        relevance: Relevance scores for each token
        ax: Matplotlib axes (creates new figure if None)
        title: Plot title
        cmap: Colormap name
        fontsize: Font size for tokens
        show_values: Whether to show relevance values below tokens
        normalize: Normalization method
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(12, len(tokens) * 0.8), 2))
    
    # Normalize relevance
    rel_norm = normalize_relevance(relevance, normalize)
    colormap = get_colormap(cmap)
    
    # Clear axes and set limits
    ax.set_xlim(0, len(tokens))
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Plot each token with background color
    for i, (token, rel) in enumerate(zip(tokens, rel_norm)):
        color = colormap(rel)
        # Add background rectangle
        rect = Rectangle((i, 0.2), 1, 0.6, facecolor=color, edgecolor='white', linewidth=0.5)
        ax.add_patch(rect)
        
        # Choose text color based on background brightness
        brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = 'white' if brightness < 0.5 else 'black'
        
        # Add token text
        ax.text(i + 0.5, 0.5, token, ha='center', va='center', 
                fontsize=fontsize, color=text_color, fontweight='bold')
        
        # Add value below if requested
        if show_values:
            ax.text(i + 0.5, 0.1, f'{relevance[i]:.2f}', ha='center', va='center',
                    fontsize=fontsize - 2, color='gray')
    
    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight='bold', pad=10)
    
    return ax


def plot_text_relevance_heatmap(
    tokens: List[str],
    relevance_dict: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = None,
    cmap: str = "hot",
    normalize: str = "minmax",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot multiple relevance methods as a heatmap with tokens.
    
    Args:
        tokens: List of token strings
        relevance_dict: Dictionary mapping method names to relevance arrays
        figsize: Figure size
        cmap: Colormap name
        normalize: Normalization method
        save_path: Path to save the figure
    
    Returns:
        Matplotlib figure
    """
    methods = list(relevance_dict.keys())
    n_methods = len(methods)
    n_tokens = len(tokens)
    
    if figsize is None:
        figsize = (max(12, n_tokens * 0.6), max(4, n_methods * 0.6))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap data
    heatmap_data = np.zeros((n_methods, n_tokens))
    for i, method in enumerate(methods):
        rel = relevance_dict[method]
        if rel is not None:
            heatmap_data[i] = normalize_relevance(rel, normalize)
    
    # Plot heatmap
    im = ax.imshow(heatmap_data, aspect='auto', cmap=cmap)
    
    # Set ticks and labels
    ax.set_xticks(range(n_tokens))
    ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(range(n_methods))
    ax.set_yticklabels(methods, fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Relevance (normalized)', fontsize=10)
    
    ax.set_title('Token Relevance Comparison', fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_text_relevance_colored(
    tokens: List[str],
    relevance_dict: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = None,
    cmap: str = "Reds",
    normalize: str = "minmax",
    save_path: Optional[str] = None,
    fontsize: int = 11,
    method_fontsize: int = 9,
    show_colorbar: bool = True
) -> plt.Figure:
    """
    Plot multiple relevance methods as colored highlighted text.
    Each method is shown as a row with tokens highlighted by relevance.
    
    Args:
        tokens: List of token strings
        relevance_dict: Dictionary mapping method names to relevance arrays
        figsize: Figure size
        cmap: Colormap name. For signed normalization, use diverging colormaps 
              like "RdBu_r", "coolwarm", "bwr" (blue=negative, white=zero, red=positive)
        normalize: Normalization method ("minmax", "signed", "abs_max", "softmax")
                   Use "signed" to show negative relevance (maps to [-1, 1])
        save_path: Path to save the figure
        fontsize: Font size for tokens
        method_fontsize: Font size for method names
        show_colorbar: Whether to show colorbar
    
    Returns:
        Matplotlib figure
    """
    methods = [m for m, r in relevance_dict.items() if r is not None]
    n_methods = len(methods)
    n_tokens = len(tokens)
    
    # Calculate figure size
    if figsize is None:
        # Estimate text width
        max_token_len = max(len(t) for t in tokens)
        text_width = n_tokens * max(0.4, max_token_len * 0.08)
        figsize = (max(10, text_width + 3), max(4, n_methods * 0.8 + 1))
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n_methods + 0.5)
    ax.axis('off')
    
    colormap = get_colormap(cmap)
    is_signed = normalize == "signed"
    
    # Method label width (fraction of figure)
    label_width = 0.18
    text_start = label_width + 0.02
    text_width = 1 - text_start - 0.02
    
    for method_idx, method in enumerate(methods):
        y_pos = n_methods - method_idx - 0.5
        rel = relevance_dict[method]
        rel_norm = normalize_relevance(rel, normalize)
        
        # Draw method name on the left
        ax.text(label_width - 0.01, y_pos, method, 
                ha='right', va='center', fontsize=method_fontsize,
                fontfamily='monospace', fontweight='bold')
        
        # Calculate token positions
        # Use proportional spacing based on token length
        token_lengths = [len(t) + 1 for t in tokens]  # +1 for spacing
        total_len = sum(token_lengths)
        
        x_pos = text_start
        for i, (token, rel_val) in enumerate(zip(tokens, rel_norm)):
            token_width = (token_lengths[i] / total_len) * text_width
            
            # For signed normalization, map [-1, 1] to [0, 1] for colormap
            if is_signed:
                color_val = (rel_val + 1) / 2  # Map [-1, 1] -> [0, 1]
            else:
                color_val = rel_val
            
            # Get background color based on relevance
            bg_color = colormap(color_val)
            
            # Draw background rectangle
            rect = Rectangle(
                (x_pos, y_pos - 0.35), token_width, 0.7,
                facecolor=bg_color, edgecolor='none', alpha=0.9
            )
            ax.add_patch(rect)
            
            # Choose text color based on background brightness
            brightness = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
            text_color = 'white' if brightness < 0.5 else 'black'
            
            # Draw token text
            ax.text(x_pos + token_width/2, y_pos, token,
                    ha='center', va='center', fontsize=fontsize,
                    color=text_color, fontfamily='monospace')
            
            x_pos += token_width
    
    # Add title
    title = 'Token Relevance by Method'
    if is_signed:
        title += ' (signed: negative ↔ positive)'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    # Add colorbar
    if show_colorbar:
        if is_signed:
            # Colorbar for signed normalization: -1 to 1
            sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(-1, 1))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', 
                                fraction=0.03, pad=0.08, aspect=40)
            cbar.set_label('Relevance (negative ↔ positive)', fontsize=10)
            cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
            cbar.set_ticklabels(['-1', '-0.5', '0', '0.5', '1'])
        else:
            sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(0, 1))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', 
                                fraction=0.03, pad=0.08, aspect=40)
            cbar.set_label('Relevance (low → high)', fontsize=10)
            cbar.set_ticks([0, 0.5, 1])
            cbar.set_ticklabels(['Low', 'Mid', 'High'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


# ============== IMAGE VISUALIZATION ==============

def plot_image_relevance(
    image: Image.Image,
    relevance: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "",
    cmap: str = "hot",
    alpha: float = 0.6,
    normalize: str = "minmax",
    patch_size: int = 16,
    model_input_size: int = 224,
    interpolation: str = "bilinear"
) -> plt.Axes:
    """
    Overlay relevance heatmap on an image.
    
    Args:
        image: PIL Image
        relevance: Relevance scores (should be num_patches = (H/patch_size) * (W/patch_size))
        ax: Matplotlib axes
        title: Plot title
        cmap: Colormap name. For signed normalization, use diverging colormaps 
              like "RdBu_r", "coolwarm", "bwr"
        alpha: Transparency of the heatmap overlay
        normalize: Normalization method ("minmax", "signed", "abs_max")
                   Use "signed" to show negative relevance
        patch_size: Size of each patch (default 16 for ViT)
        model_input_size: Model input image size (default 224)
        interpolation: Interpolation method for upscaling
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    # Resize image to model input size for consistent visualization
    img_resized = image.resize((model_input_size, model_input_size), Image.BILINEAR)
    img_array = np.array(img_resized)
    h, w = img_array.shape[:2]
    
    # Calculate grid size based on model input size
    grid_h = model_input_size // patch_size
    grid_w = model_input_size // patch_size
    
    # Reshape relevance to grid
    rel_grid = relevance.reshape(grid_h, grid_w)
    
    # Normalize
    rel_norm = normalize_relevance(rel_grid, normalize)
    is_signed = normalize == "signed"
    
    # Display original image
    ax.imshow(img_array)
    
    # Overlay heatmap with appropriate normalization
    if is_signed:
        # For signed: center colormap at 0, range [-1, 1]
        norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        heatmap = ax.imshow(
            rel_norm, 
            cmap=cmap, 
            alpha=alpha,
            norm=norm,
            extent=[0, w, h, 0],
            interpolation=interpolation
        )
    else:
        heatmap = ax.imshow(
            rel_norm, 
            cmap=cmap, 
            alpha=alpha,
            extent=[0, w, h, 0],
            interpolation=interpolation
        )
    
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    
    return ax


def plot_image_relevance_grid(
    image: Image.Image,
    relevance_dict: Dict[str, np.ndarray],
    ncols: int = 4,
    figsize: Tuple[int, int] = None,
    cmap: str = "hot",
    alpha: float = 0.6,
    normalize: str = "minmax",
    patch_size: int = 16,
    model_input_size: int = 224,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot multiple relevance methods as a grid of image overlays.
    
    Args:
        image: PIL Image
        relevance_dict: Dictionary mapping method names to relevance arrays
        ncols: Number of columns in the grid
        figsize: Figure size
        cmap: Colormap name
        alpha: Transparency of heatmap
        normalize: Normalization method
        patch_size: Patch size for ViT
        model_input_size: Model input image size (default 224)
        save_path: Path to save the figure
    
    Returns:
        Matplotlib figure
    """
    methods = list(relevance_dict.keys())
    n_methods = len(methods)
    nrows = (n_methods + ncols - 1) // ncols
    
    if figsize is None:
        figsize = (ncols * 4, nrows * 4)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if n_methods == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, method in enumerate(methods):
        row, col = idx // ncols, idx % ncols
        ax = axes[row, col]
        
        rel = relevance_dict[method]
        if rel is not None:
            plot_image_relevance(
                image, rel, ax=ax, title=method, cmap=cmap,
                alpha=alpha, normalize=normalize, patch_size=patch_size,
                model_input_size=model_input_size
            )
        else:
            # Resize image for consistency
            img_resized = image.resize((model_input_size, model_input_size), Image.BILINEAR)
            ax.imshow(np.array(img_resized))
            ax.set_title(f"{method}\n(N/A)", fontsize=10)
            ax.axis('off')
    
    # Hide empty subplots
    for idx in range(n_methods, nrows * ncols):
        row, col = idx // ncols, idx % ncols
        axes[row, col].axis('off')
    
    plt.suptitle('Relevance Map Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# ============== COMBINED VISUALIZATION ==============

def plot_all_relevance(
    input_data: Union[Image.Image, List[str]],
    relevance_dict: Dict[str, np.ndarray],
    is_image: bool = True,
    ncols: int = 4,
    figsize: Tuple[int, int] = None,
    cmap: str = "hot",
    alpha: float = 0.6,
    normalize: str = "minmax",
    patch_size: int = 16,
    model_input_size: int = 224,
    save_path: Optional[str] = None,
    title: str = "Relevance Comparison"
) -> plt.Figure:
    """
    Universal function to plot relevance for either text or image.
    
    Args:
        input_data: Either a PIL Image or list of tokens
        relevance_dict: Dictionary mapping method names to relevance arrays
        is_image: Whether input is an image
        ncols: Number of columns in grid
        figsize: Figure size
        cmap: Colormap name
        alpha: Transparency (for images)
        normalize: Normalization method
        patch_size: Patch size (for images)
        model_input_size: Model input image size (default 224)
        save_path: Path to save figure
        title: Main title
    
    Returns:
        Matplotlib figure
    """
    if is_image:
        fig = plot_image_relevance_grid(
            input_data, relevance_dict, ncols=ncols, figsize=figsize,
            cmap=cmap, alpha=alpha, normalize=normalize, 
            patch_size=patch_size, model_input_size=model_input_size,
            save_path=save_path
        )
    else:
        fig = plot_text_relevance_heatmap(
            input_data, relevance_dict, figsize=figsize,
            cmap=cmap, normalize=normalize, save_path=save_path
        )
    
    return fig


def create_summary_figure(
    input_data: Union[Image.Image, List[str]],
    relevance_dict: Dict[str, np.ndarray],
    is_image: bool = True,
    prediction_info: Optional[str] = None,
    cmap: str = "hot",
    normalize: str = "minmax",
    alpha: float = 0.7, #0.85,
    save_path: Optional[str] = None,
    patch_size: int = 16,
    model_input_size: int = 224
) -> plt.Figure:
    """
    Create a comprehensive summary figure with original input and all relevance maps.
    
    Args:
        input_data: PIL Image or list of tokens
        relevance_dict: Method name -> relevance array
        is_image: Whether input is an image
        prediction_info: Optional string with model prediction info
        cmap: Colormap name. For signed normalization, use diverging colormaps 
              like "RdBu_r", "coolwarm", "bwr"
        normalize: Normalization method ("minmax", "signed")
                   Use "signed" to show negative relevance (maps to [-1, 1])
        alpha: Transparency of heatmap overlay (0=transparent, 1=opaque). Default 0.85
        save_path: Path to save figure
        patch_size: Patch size used by the model (default 16 for ViT)
        model_input_size: Model input image size (default 224)
    
    Returns:
        Matplotlib figure
    """
    methods = [m for m, r in relevance_dict.items() if r is not None]
    n_methods = len(methods)
    is_signed = normalize == "signed"
    
    if is_image:
        # For images: show original + all methods
        ncols = min(4, n_methods + 1)
        nrows = (n_methods + ncols) // ncols
        figsize = (ncols * 4, nrows * 4 + 1.5)  # Extra space for colorbar on top
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes = np.atleast_2d(axes)
        
        # Resize image to model input size for consistent visualization
        img_resized = input_data.resize((model_input_size, model_input_size), Image.BILINEAR)
        img_array = np.array(img_resized)
        h, w = img_array.shape[:2]
        
        # Original image
        axes[0, 0].imshow(img_array)
        axes[0, 0].set_title("Original Image", fontsize=11, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Calculate grid size based on model input size
        grid_h, grid_w = model_input_size // patch_size, model_input_size // patch_size
        
        # Relevance maps
        for idx, method in enumerate(methods):
            row, col = (idx + 1) // ncols, (idx + 1) % ncols
            ax = axes[row, col]
            rel = relevance_dict[method]
            
            # Reshape relevance to grid
            rel_grid = rel.reshape(grid_h, grid_w)
            rel_norm = normalize_relevance(rel_grid, normalize)
            
            ax.imshow(img_array)
            
            if is_signed:
                # For signed: center colormap at 0, range [-1, 1]
                norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
                ax.imshow(rel_norm, cmap=cmap, alpha=alpha, norm=norm,
                         extent=[0, w, h, 0], interpolation='bilinear')
            else:
                ax.imshow(rel_norm, cmap=cmap, alpha=alpha, 
                         extent=[0, w, h, 0], interpolation='bilinear')
            
            ax.set_title(method, fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Hide empty subplots
        for idx in range(n_methods + 1, nrows * ncols):
            row, col = idx // ncols, idx % ncols
            axes[row, col].axis('off')
        
        # Add colorbar at the TOP
        if is_signed:
            # Make room at the top for colorbar
            fig.subplots_adjust(top=0.88)
            
            # Create colorbar axes at top
            cbar_ax = fig.add_axes([0.15, 0.92, 0.7, 0.025])  # [left, bottom, width, height]
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
            cbar.set_label('Relevance (negative ↔ positive)', fontsize=11, labelpad=8)
            cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
            cbar.ax.xaxis.set_ticks_position('bottom')
            cbar.ax.xaxis.set_label_position('top')
    
    else:
        # For text: colored highlighted text view
        text_cmap = cmap if cmap != "hot" else "RdBu_r" if is_signed else "Reds"
        fig = plot_text_relevance_colored(input_data, relevance_dict, 
                                          cmap=text_cmap, normalize=normalize)
    
    # Add prediction info
    if prediction_info and is_image:
        fig.suptitle(prediction_info, fontsize=12, y=0.99)
    
    plt.tight_layout(rect=[0, 0, 1, 0.90])  # Leave room for colorbar at top
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

