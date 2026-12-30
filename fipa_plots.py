"""
Functions to plot comparisons between different fringe image processing algorithms (FIPAs).
"""

import cmasher as cmr
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colors import Normalize


def set_plot_style(parameters=None):
    """Some nice default parameters for plot styling. Use parameters dictionary argument when calling the function to make adjustments"""
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 18
    plt.rcParams['font.serif'] = ['Computer Modern']
    plt.rcParams['grid.linewidth'] = 1
    plt.rcParams['axes.labelsize'] = 18
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['xtick.labelsize'] = 15
    plt.rcParams['axes.labelpad'] = -1
    plt.rcParams['ytick.labelsize'] = 15
    plt.rcParams['lines.markersize'] = 14
    plt.rcParams['lines.linewidth'] = 2
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["figure.facecolor"] = "none"
    plt.rcParams["axes.facecolor"] = "none"
    plt.rcParams["savefig.facecolor"] = "none"
    plt.rcParams["savefig.transparent"] = True
    plt.rcParams['savefig.dpi'] = 900
    if parameters is not None:
        for key, value in parameters.items():
            plt.rcParams[key] = value

class TransposedGridSpec:
    def __init__(self, gs):
        self.gs = gs
    def __getitem__(self, key):
        # If indexed with [row, col], flip it to [col, row]
        if isinstance(key, tuple) and len(key) == 2:
            return self.gs[key[1], key[0]]
        return self.gs[key]

def frequency_domain_plot(I, ax=None):
    n, m = I.shape
    created_fig = False
    set_plot_style({"axes.grid": False})
    custom_cmap = "gray"
    if ax is None:
        fig, ax = plt.subplots(1,1)
        created_fig = True
    norm = Normalize(vmin=np.min(I), vmax=np.max(I))
    im = ax.imshow(I, cmap=custom_cmap, norm=norm)
    ax.set_ylim(len(I), 0)
    ax.invert_yaxis()
    ax.set_xticks([0, m//2, m-1])
    ax.set_xticklabels(["-0.5", '0', '0.5'])
    ax.set_yticks([0, n//2, n-1])
    ax.set_yticklabels(["-0.5", '0', '0.5'])
    ax.set_ylabel("$f_y/f_\mathrm{s}$", labelpad=-5)
    ax.set_xlabel("$f_x/f_\mathrm{s}$", labelpad=0)
    if created_fig:
        cax = ax.inset_axes((1.05, 0, 0.05, 1.0))
        fig.colorbar(im, cax=cax)
        plt.show()
    else:
        return ax

def plot_sparsity_comparison(arr, optimal_window, optimal_polyorder):
    from fringe_image_processing_rtftp import collapse_array_to_metric
    fig, ax=plt.subplots(9, 4)
    kurtosis    = collapse_array_to_metric(arr, method="kurtosis", axis=0, clean_baseline=True)
    l4norm      = collapse_array_to_metric(arr, method="l4norm", axis=0, clean_baseline=True)
    entropy     = collapse_array_to_metric(arr, method="entropy", axis=0, clean_baseline=True)
    l2l1ratio   = collapse_array_to_metric(arr, method="l2l1ratio", axis=0, clean_baseline=True)
    hoyer       = collapse_array_to_metric(arr, method="hoyer", axis=0, clean_baseline=True)
    gini        = collapse_array_to_metric(arr, method="gini", axis=0, clean_baseline=True)
    pq          = collapse_array_to_metric(arr, method="pq", axis=0, clean_baseline=True)
    std         = collapse_array_to_metric(arr, method="std", axis=0, clean_baseline=True)
    ma          = collapse_array_to_metric(arr, method="max", axis=0, clean_baseline=True)
    kurtosis_inv_curv   = -sp.signal.savgol_filter(kurtosis, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    l4norm_inv_curv     = -sp.signal.savgol_filter(l4norm, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    entropy_inv_curv    = -sp.signal.savgol_filter(entropy, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    l2l1ratio_inv_curv  = -sp.signal.savgol_filter(l2l1ratio, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    hoyer_inv_curv      = -sp.signal.savgol_filter(hoyer, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    gini_inv_curv       = -sp.signal.savgol_filter(gini, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    pq_inv_curv         = -sp.signal.savgol_filter(pq, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    std_inv_curv        = -sp.signal.savgol_filter(std, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    ma_inv_curv         = -sp.signal.savgol_filter(ma, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    kurtosis_antisym    = kurtosis - kurtosis[::-1]         
    l4norm_antisym      = l4norm - l4norm[::-1]             
    entropy_antisym     = entropy - entropy[::-1]           
    l2l1ratio_antisym   = l2l1ratio - l2l1ratio[::-1]       
    hoyer_antisym       = hoyer - hoyer[::-1]               
    gini_antisym        = gini - gini[::-1]                 
    pq_antisym          = pq - pq[::-1]                     
    std_antisym         = std - std[::-1]                   
    ma_antisym          = ma - ma[::-1]       
    kurtosis_antisym_inv_curv   = -sp.signal.savgol_filter(kurtosis_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    l4norm_antisym_inv_curv     = -sp.signal.savgol_filter(l4norm_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    entropy_antisym_inv_curv    = -sp.signal.savgol_filter(entropy_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    l2l1ratio_antisym_inv_curv  = -sp.signal.savgol_filter(l2l1ratio_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    hoyer_antisym_inv_curv      = -sp.signal.savgol_filter(hoyer_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    gini_antisym_inv_curv       = -sp.signal.savgol_filter(gini_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    pq_antisym_inv_curv         = -sp.signal.savgol_filter(pq_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    std_antisym_inv_curv        = -sp.signal.savgol_filter(std_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')
    ma_antisym_inv_curv         = -sp.signal.savgol_filter(ma_antisym, window_length=optimal_window, polyorder=optimal_polyorder, deriv=2, mode='interp')              
    ax[0,0].plot(kurtosis)
    ax[1,0].plot(l4norm)
    ax[2,0].plot(entropy)
    ax[3,0].plot(l2l1ratio)
    ax[4,0].plot(hoyer)
    ax[5,0].plot(gini)
    ax[6,0].plot(pq)
    ax[7,0].plot(std)
    ax[8,0].plot(ma)
    ax[0,1].plot(kurtosis_inv_curv)
    ax[1,1].plot(l4norm_inv_curv)
    ax[2,1].plot(entropy_inv_curv)
    ax[3,1].plot(l2l1ratio_inv_curv)
    ax[4,1].plot(hoyer_inv_curv)
    ax[5,1].plot(gini_inv_curv)
    ax[6,1].plot(pq_inv_curv)
    ax[7,1].plot(std_inv_curv)
    ax[8,1].plot(ma_inv_curv)
    ax[0,2].plot(kurtosis_antisym)
    ax[1,2].plot(l4norm_antisym)
    ax[2,2].plot(entropy_antisym)
    ax[3,2].plot(l2l1ratio_antisym)
    ax[4,2].plot(hoyer_antisym)
    ax[5,2].plot(gini_antisym)
    ax[6,2].plot(pq_antisym)
    ax[7,2].plot(std_antisym)
    ax[8,2].plot(ma_antisym)
    ax[0,3].plot(kurtosis_antisym_inv_curv)
    ax[1,3].plot(l4norm_antisym_inv_curv)
    ax[2,3].plot(entropy_antisym_inv_curv)
    ax[3,3].plot(l2l1ratio_antisym_inv_curv)
    ax[4,3].plot(hoyer_antisym_inv_curv)
    ax[5,3].plot(gini_antisym_inv_curv)
    ax[6,3].plot(pq_antisym_inv_curv)
    ax[7,3].plot(std_antisym_inv_curv)
    ax[8,3].plot(ma_antisym_inv_curv)
    ax[0,0].set_ylabel("kurtosis")
    ax[1,0].set_ylabel("l4")
    ax[2,0].set_ylabel("entropy")
    ax[3,0].set_ylabel("l2l1ratio")
    ax[4,0].set_ylabel("hoyer")
    ax[5,0].set_ylabel("gini")
    ax[6,0].set_ylabel("pq mean")
    ax[7,0].set_ylabel("std")
    ax[8,0].set_ylabel("max")
    ax[0,0].set_title("Collapse")
    ax[0,1].set_title("Inverted Curvature")
    ax[0,2].set_title("SymDiff")
    ax[0,3].set_title("SymDiffInvC")
    fig.set_tight_layout(True)
    plt.show()

def plot_fringe_image(I, ax=None):
    n, m = I.shape
    created_fig = False
    set_plot_style({"axes.grid": False})
    cm = "gray"
    if ax is None:
        fig, ax = plt.subplots(1,1)
        created_fig = True
    norm = Normalize(vmin=np.min(I), vmax=np.max(I))
    im = ax.imshow(I, cmap=cm, norm=norm)
    ax.set_ylim(len(I), 0)
    ax.invert_yaxis()
    ax.set_xticks([0, m-1])
    ax.set_xticklabels(['0', '$M$'])
    ax.set_yticks([0, n-1])
    ax.set_yticklabels(['0', '$N$'])
    ax.set_ylabel("$y/\mathrm{px}$", labelpad=-5)
    ax.set_xlabel("$x/\mathrm{px}$", labelpad=-5)
    if created_fig:
        cax = ax.inset_axes((1.05, 0, 0.05, 1.0))
        fig.colorbar(im, cax=cax)
        plt.show()
    else:
        return ax


def plot_dtcwt_levels(coeffs):
    plot_lut = {0: (0,0), 1: (1,0), 2: (1,1), 3: (1,2), 4: (1,3), 5: (0,3)}
    base_size = 5
    set_plot_style({"axes.grid": False})
    # 1. Standard figure setup (no extra spacing arguments to keep images large)
    fig = plt.figure(figsize=(2 * base_size, base_size))
    grid = fig.add_gridspec(2, 4)
    separator_axes = []
    for k in range(0, len(coeffs.highpasses)):
        # Plot the subbands
        for slice_idx in range(coeffs.highpasses[k].shape[2]):
            ax = fig.add_subplot(grid[plot_lut[slice_idx]])
            ax.imshow(np.abs(coeffs.highpasses[k][::-1,:,slice_idx]), 
                    cmap="gray", clim=(0, 1), aspect="auto")
            ax.set_axis_off()
        # Store the hole location for later
        separator_axes.append(grid[0, 1:3])
        # Recurse: Standard gridspec without adding extra whitespace
        grid = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=grid[0, 1:3])
        """
        # --- DRAW FLOATING U-LINES ---
        for spec in separator_axes[:-1]:
            ax_sep = fig.add_subplot(spec)
            ax_sep.patch.set_alpha(0.0)
            ax_sep.axis('off')
            # Calculate padding relative to this specific nesting level
            # We use a small negative offset to push the line into the whitespace
            pad = 0.02  # 5% of the axis width/height
            # Line Style
            style = {'color': 'black', 'linewidth': 2,}
            # 1. Create lines relative to the axis (transAxes)
            # 2. IMPORTANT: set clip_on=False so they render outside the box
            # Left Line: x=-pad, y from -pad to 1
            l = mlines.Line2D([-pad, -pad], [-pad, 1], transform=ax_sep.transAxes, 
                            clip_on=False, **style)
            # Right Line: x=1+pad, y from -pad to 1
            r = mlines.Line2D([1+pad, 1+pad], [-pad, 1], transform=ax_sep.transAxes, 
                            clip_on=False, **style)
            # Bottom Line: connect the bottom corners
            b = mlines.Line2D([-pad, 1+pad], [-pad, -pad], transform=ax_sep.transAxes, 
                            clip_on=False, **style)
            ax_sep.add_line(l)
            ax_sep.add_line(r)
            ax_sep.add_line(b)
        """
    plt.tight_layout()
    plt.show()

def plot_fipa_comparisons(I, unwrap_phase_m1, 
                                unwrap_phase_m2,
                                unwrap_phase_m3,
                                unwrap_phase_m4,
                                unwrap_phase_m5, shape=None):
    k = 1        
    set_plot_style({"axes.grid": False, 'text.latex.preamble': r'\usepackage{amsfonts}', "axes.titlesize":17})
    # 1. Figure setup with constrained layout
    fig = plt.figure(figsize=(10, 4 + len(I)), layout="constrained")
    # 2. GridSpec for custom column spacing
    gs = fig.add_gridspec(len(I), 6)
    gs = TransposedGridSpec(gs)
    col0_axes, col1_axes, col2_axes, col3_axes, col4_axes, col5_axes = [], [], [], [], [], []
    for i in range(len(I)):
        rang1 = np.ceil(np.percentile(np.abs((unwrap_phase_m1[k]-shape[i][np.newaxis,:])), 50) / (np.pi / 2)) * (np.pi / 2)
        rang2 = np.ceil(np.percentile(np.abs((unwrap_phase_m2[k]-shape[i][np.newaxis,:])), 50) / (np.pi / 2)) * (np.pi / 2)
        rang3 = np.ceil(np.percentile(np.abs((unwrap_phase_m3[k]-shape[i][np.newaxis,:])), 50) / (np.pi / 2)) * (np.pi / 2)
        rang4 = np.ceil(np.percentile(np.abs((unwrap_phase_m4[k]-shape[i][np.newaxis,:])), 50) / (np.pi / 2)) * (np.pi / 2)
        rang5 = np.ceil(np.percentile(np.abs((unwrap_phase_m5[k]-shape[i][np.newaxis,:])), 50) / (np.pi / 2)) * (np.pi / 2)
        rang = np.max((rang1, rang2, rang3, rang4, rang5))
        # 3. Initialize axes skipping the spacer columns
        ax0 = fig.add_subplot(gs[0, i])
        ax1 = fig.add_subplot(gs[1, i], sharex=ax0)
        ax2 = fig.add_subplot(gs[2, i], sharex=ax0)
        ax3 = fig.add_subplot(gs[3, i], sharex=ax0)
        ax4 = fig.add_subplot(gs[4, i], sharex=ax0)
        ax5 = fig.add_subplot(gs[5, i], sharex=ax0)
        col_axes = [ax0, ax1, ax2, ax3, ax4, ax5]
        col0_axes.append(ax0)
        col1_axes.append(ax1)
        col2_axes.append(ax2)
        col3_axes.append(ax3)
        col4_axes.append(ax4)
        col5_axes.append(ax5)
        # Plot images
        img = ax0.imshow(I[i][k][::-1], cmap="gray", norm=Normalize(vmin=0, vmax=1))
        im_m1 = ax1.imshow((unwrap_phase_m1[i]-shape[i])[::-1], cmap=cmr.emergency, norm=Normalize(vmin=-rang, vmax=rang))
        im_m2 = ax2.imshow((unwrap_phase_m2[i]-shape[i])[::-1], cmap=cmr.emergency, norm=Normalize(vmin=-rang, vmax=rang))
        im_m3 = ax3.imshow((unwrap_phase_m3[i]-shape[i])[::-1], cmap=cmr.emergency, norm=Normalize(vmin=-rang, vmax=rang))
        im_m4 = ax4.imshow((unwrap_phase_m4[i]-shape[i])[::-1], cmap=cmr.emergency, norm=Normalize(vmin=-rang, vmax=rang))
        im_m5 = ax5.imshow((unwrap_phase_m5[i]-shape[i])[::-1], cmap=cmr.emergency, norm=Normalize(vmin=-rang, vmax=rang))
        # --- Titles (Row 0 only) ---
        if i == 0:
            ax0.set_title("Fringe image")
            ax1.set_title("3PSP")
            ax2.set_title("RTFTP")
            ax3.set_title("DT$\mathbb{C}$WT")
            ax4.set_title("2SRTP")
            ax5.set_title("D4-PS")
            axes_to_shift = []
        else:
            ax0.tick_params(labelleft=False)
            ax1.tick_params(labelleft=False)
            ax2.tick_params(labelleft=False)
            ax3.tick_params(labelleft=False)
            ax4.tick_params(labelleft=False)
            ax5.tick_params(labelleft=False)
        axes_to_shift.extend([ax1, ax2, ax3, ax4, ax5])
        # Force y-ticks ON for cols 0 and 1; OFF for cols 2 and 3
        ax0.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        ax1.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        ax2.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        ax3.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        ax4.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        ax5.tick_params(
            left=False, right=False, top=False, bottom=False,
            labelleft=False, labelright=False, labeltop=False, labelbottom=False)
    all_columns = [col0_axes, col1_axes, col2_axes, col3_axes, col4_axes, col5_axes]
    # 1. Force the layout engine to calculate exact image sizes first
    plt.tight_layout() 
    fig.canvas.draw() 
    # Define exactly how much space you want
    cbar_gap = 0.08   # A larger gap after column 0 to fit the colorbar
    tight_gap_x = 0.01  # A tiny gap to squeeze columns 1 through 5 closely together
    # We skip column 0 (it stays where it is) and shift columns 1 through 5
    for col_idx in range(1, len(all_columns)):
        # Choose which gap to apply based on the column we are looking at
        current_gap = cbar_gap if col_idx == 1 else tight_gap_x
        # Look at the top image of the PREVIOUS column to find its right edge (x1)
        # Because we are looping, this edge was updated on the last pass!
        prev_right_edge = all_columns[col_idx - 1][0].get_position().x1
        # Calculate the new left edge for the CURRENT column
        new_x0 = prev_right_edge + current_gap
        # Apply this new x0 to every axis in the current column
        for ax in all_columns[col_idx]:
            pos = ax.get_position()
            # [new_x, original_y, original_width, original_height]
            ax.set_position([new_x0, pos.y0, pos.width, pos.height])
    tight_gap_y = 0.01
    for r_idx in range(1, len(I)):
        # Find the bottom edge (y0) of the row immediately above this one
        # (We can just check column 0 as the reference)
        prev_bottom = all_columns[0][r_idx - 1].get_position().y0
        for c_idx in range(len(all_columns)):
            ax = all_columns[c_idx][r_idx]
            pos = ax.get_position()
            # New top edge = previous bottom edge - gap
            # New bottom edge (y0) = new top edge - height
            new_y0 = prev_bottom - tight_gap_y - pos.height
            # Apply the vertical shift
            ax.set_position([pos.x0, new_y0, pos.width, pos.height])
    # ---------------------------------------------------------
    # COLORBAR 1: Spanning Column 0 using inset_axes
    # ---------------------------------------------------------
    top_ax_0 = col0_axes[0]
    bot_ax_0 = col0_axes[-1]
    # Get their exact bounding boxes
    top_pos_0 = top_ax_0.get_position()
    bot_pos_0 = bot_ax_0.get_position()
    # Calculate the stretch (how many times taller the colorbar needs to be than the top plot)
    relative_height = (top_pos_0.y1 - bot_pos_0.y0) / top_pos_0.height
    # Calculate how far down it needs to drop (this will be a negative number)
    relative_y = (bot_pos_0.y0 - top_pos_0.y0) / top_pos_0.height
    # Create the inset axes: [x, y, width, height] relative to top_ax_0
    # x = 1.05 (just to the right), width = 0.05 (5% of the image width)
    cax_0 = top_ax_0.inset_axes([1.1, relative_y, 0.075, relative_height])
    cbar = fig.colorbar(img, cax=cax_0)
    # ---------------------------------------------------------
    # COLORBAR 2: Spanning Column 5 using inset_axes
    # ---------------------------------------------------------
    top_ax_5 = col5_axes[0]
    bot_ax_5 = col5_axes[-1]
    top_pos_5 = top_ax_5.get_position()
    bot_pos_5 = bot_ax_5.get_position()
    relative_height_5 = (top_pos_5.y1 - bot_pos_5.y0) / top_pos_5.height
    relative_y_5 = (bot_pos_5.y0 - top_pos_5.y0) / top_pos_5.height
    cax_5 = top_ax_5.inset_axes([1.1, relative_y_5, 0.075, relative_height_5])
    cbar = fig.colorbar(im_m5, cax=cax_5, label=r"$\Delta\varphi / \mathrm{rad}$")
    X_POSITION = 6
    # Set the coordinates for the y-axis label of the colorbar
    cbar.ax.yaxis.set_label_coords(X_POSITION, 0.5)
    cbar.ax.yaxis.set_major_locator(ticker.MultipleLocator(base=np.pi/4))
    # 3. Apply the custom text formatting to those ticks
    cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(pi_formatter))
    for label in cbar.ax.get_yticklabels():
        if label.get_text() != '0':
            font_size_adjustment_factor = 1.4481377653183820584701641970364
            label.set_fontsize(label.get_fontsize() * font_size_adjustment_factor)
    for a in col_axes:
        a.invert_yaxis()
    fig.canvas.draw() 
    plt.show()

def pi_formatter(x, pos):
    """Converts float values into pi fractions."""
    # Count how many (pi/4) intervals fit into the value x
    n = int(np.round(x / (np.pi / 4)))
    if n == 0:
        return "0"
    elif n == 1:
        return r"$\frac{\pi}{4}$"
    elif n == 2:
        return r"$\frac{\pi}{2}$"
    elif n == 4:
        return r"$\pi$"
    elif n == -1:
        return r"$-\frac{\pi}{4}$"
    elif n == -2:
        return r"$-\frac{\pi}{2}$"
    elif n == -4:
        return r"$-\pi$"
    elif n % 4 == 0:
        return rf"${n//4}\pi$"
    elif n % 2 == 0:
        return rf"$\frac{{{n//2}\pi}}{2}$"
    else:
        return rf"$\frac{{{n}\pi}}{4}$"
