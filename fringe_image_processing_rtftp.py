import time

import cv2
import numpy as np
import ray
import scipy as sp
import skimage

from fringe_image_processing_utils import relative_phase

# ======================================================================
# HELPER FUNCTIONS TO FIND GLOBALLY OPTIMIZED SAVISTZKY GOLAY FILTER
# PARAMETERS. THIS IS IN CONTRAST TO THE ORIGINAL IMPLEMENTATION 
# BASED ON THE ALGORITHM DESCRIBED BY KRISHNAN ET AL., 2012
# https://doi.org/10.1109/TSP.2012.2225055
# ======================================================================

def estimate_sigma_second_diff(y):
    """Estimate the noise standard deviation from second differences.
    --- Details --------------------------------------------------------
        Twice differencing removes slow trends, so mostly noise remains.
        The median keeps outliers from dominating, 0.6745 converts it to a
        standard deviation, and sqrt(6) undoes the noise gain of the
        second difference. Assumes independent Gaussian noise.
    --- Args -----------------------------------------------------------
        - y (array_like): 1D signal.
    --- Returns --------------------------------------------------------
        - sigma (float): Estimated noise standard deviation.
    """
    second_diff = np.diff(y, n=2)
    sigma = np.median(np.abs(second_diff)) / (0.6745 * np.sqrt(6))
    return sigma if sigma > 0 else 1e-6

def compute_trace_fast(n, window_length, polyorder):
    """Compute trace(H) of a Savitzky-Golay filter without building H.
    --- Details --------------------------------------------------------
        H is the n x n matrix that maps the raw signal to the smoothed one.
        Its trace is the effective number of degrees of freedom. All
        interior samples share the central filter coefficient, so only the
        window_length // 2 samples at each end are computed one by one.
        The result is exact up to rounding for mode='interp'.
    --- Args -----------------------------------------------------------
        - n (int): Number of samples in the signal.
        - window_length (int): Odd window length of the filter.
        - polyorder (int): Polynomial order (< window_length).
    --- Returns --------------------------------------------------------
        trace (float): trace(H)
    """
    m = window_length // 2
    # central coefficient
    coeffs = sp.signal.savgol_coeffs(window_length, polyorder)
    h0 = coeffs[m]
    # interior contribution
    trace = (n - 2 * m) * h0
    # boundary corrections (exact)
    for i in range(m):
        e = np.zeros(n)
        e[i] = 1.0
        filtered = sp.signal.savgol_filter(e, window_length, polyorder, mode='interp')
        trace += filtered[i]
    for i in range(n - m, n):
        e = np.zeros(n)
        e[i] = 1.0
        filtered = sp.signal.savgol_filter(e, window_length, polyorder, mode='interp')
        trace += filtered[i]
    return trace

def get_optimal_sg_params_sure(y_data, mode='window', window_val=None, poly_val=3, max_window=101, max_poly=15, u_param=0.0, adaptation='global'):
    """Find the best Savitzky-Golay window and polynomial order with SURE.
    --- Details --------------------------------------------------------
        Smooths the signal with every candidate setting and keeps the one
        with the lowest Stein's unbiased risk estimate (SURE):
            mean((smoothed - y_data)**2) + 2 * sigma**2 * trace(H) / n
            - sigma**2 + u_param * sigma**2 * mean(gradient**2)
        sigma is the estimated noise level, H the filter matrix, and
        gradient the slope of the smoothed signal. Only odd windows and
        odd orders are tested. With adaptation='local', both means are
        replaced by the values at each sample.
    --- Args -----------------------------------------------------------
        - y_data (array_like): 1-D, evenly sampled noisy signal without NaN.
        - mode="window" (str): What to optimize: 'window', 'polyorder', or
            'both' (tests all combinations, slowest).
        - window_val=None (int): Fixed odd window length. Required for
            mode='polyorder', otherwise ignored. 
        - poly_val=3 (int): Fixed odd polynomial order. Used for
            mode='window', otherwise ignored.
        - max_window=101 (int): Upper limit for tested windows, not
            included itself. Windows also stay shorter than the signal.
        - max_poly=15 (int): Highest polynomial order to test.
        - u_param=0 (float): Strength of the penalty on steep slopes
            in the smoothed signal. Higher values favor smoother results,
            0 turns it off.
        - adaptation="global" (str): 'global' finds one setting for the
            whole signal, 'local' one per sample.
    --- Returns --------------------------------------------------------
        - best_window, best_poly: as two ints for 'global' or two
            int arrays of length n for 'local'. If the signal or
            max_window is too small to test anything, the optimized values
            are None for 'global' and 0 for 'local'.
    --- Notes ----------------------------------------------------------
        Algorithm based on Krishnan et al., 2012,
        https://doi.org/10.1109/TSP.2012.2225055. Unlike the original,
        it can also find one global setting for the whole signal.
    """
    n = len(y_data)
    sigma = estimate_sigma_second_diff(y_data)
    # 1. Initialize trackers based on adaptation mode
    if adaptation == 'local':
        best_window = np.zeros(n, dtype=int)
        best_poly = np.zeros(n, dtype=int)
        min_sure = np.full(n, float('inf'))
    elif adaptation == 'global':
        best_window = None
        best_poly = None
        min_sure = float('inf')
    else:
        raise ValueError("adaptation must be 'global' or 'local'")
    # 2. Define the search space (Enforcing odd-orders)
    if mode == 'window':
        if poly_val is None or poly_val % 2 == 0:
            raise ValueError("Must provide an odd 'poly_val' when optimizing for 'window'.")
        p_range = [poly_val]
        min_w = poly_val + 2 if (poly_val + 2) % 2 != 0 else poly_val + 3
        w_range = range(min_w, min(max_window, n), 2)
        # FIX: Preserve array structure if local
        if adaptation == 'local':
            best_poly = np.full(n, poly_val, dtype=int)
        else:
            best_poly = poly_val
    elif mode == 'polyorder':
        if window_val is None or window_val % 2 == 0:
            raise ValueError("Must provide an odd 'window_val' when optimizing for 'polyorder'.")
        w_range = [window_val]
        p_range = range(1, min(window_val, max_poly + 1), 2)
        # FIX: Preserve array structure if local
        if adaptation == 'local':
            best_window = np.full(n, window_val, dtype=int)
        else:
            best_window = window_val
    elif mode == 'both':
        w_range = range(5, min(max_window, n), 2) 
    else:
        raise ValueError("mode must be 'window', 'polyorder', or 'both'")
    # 3. Execute the Grid Search
    for w in w_range:
        current_p_range = range(1, min(w, max_poly + 1), 2) if mode == 'both' else p_range
        for p in current_p_range:
            y_smd = sp.signal.savgol_filter(y_data, w, p, mode='interp')
            trace_H = compute_trace_fast(n, w, p)
            # Point-wise regularization penalty computation
            if u_param > 0:
                dy_smd = np.gradient(y_smd)
                reg_penalty_array = (u_param * sigma**2) * (dy_smd ** 2)
            else:
                reg_penalty_array = np.zeros(n)
            if adaptation == 'local':
                # Local SURE calculation using point-wise MSE
                pointwise_mse = (y_smd - y_data) ** 2
                sure = pointwise_mse + (2 * sigma**2 / n) * trace_H - sigma**2 + reg_penalty_array
                # Update best parameters per sample
                update_mask = sure < min_sure
                min_sure[update_mask] = sure[update_mask]
                best_window[update_mask] = w
                best_poly[update_mask] = p
            else:  # global
                # Global SURE calculation
                mse = np.mean((y_smd - y_data) ** 2)
                reg_penalty_global = np.mean(reg_penalty_array)
                sure = mse + (2 * sigma**2 / n) * trace_H - sigma**2 + reg_penalty_global
                if sure < min_sure:
                    min_sure = sure
                    best_window = w
                    best_poly = p
    return best_window, best_poly

# ======================================================================
# FUNCTIONS TO DETERMINE THE RELEVANT PARAMTERS FOR BAND-PASS FILTERING
# IN THE SPATIAL FREQUENCY DOMAIN WITH RADON TRANSFORM-BASED 
# FOURIER TRANSFORM PROFILOMETRY
# Cutoff frequency
# Carrier frequency
# Fringe orientation angle theta1
# ======================================================================

def _cutoff_frequency(distribution, x, x0, mean_filtered=False, candidates=True):
    """Determines the cutoff frequency for the highpass filter (also for the lowpass filter).
    --- Details --------------------------------------------------------
        The Radon transform of the frequency spectrum at the angle of the fringe wave number is a trimodal distribution.
        This function determines the approximate radial distance of the carrier frequency component (mean of the minor mode)
        by finding the most salient peak (good against noisy data), then it determines the most salient valley between
        the major and the minor mode.
    --- Args -----------------------------------------------------------
        - distribution: The trimodal distribution.
        - x (ndarray): Value range.
        - x0 (ndarray): 1D array containing the Radon transform under the angle of the carrier frequency component. 
        - mean_filtered=False (bool): Toggles mean filtering of the distribution.
        - candidates=True (bool): Toggles determination of candidate points.
    --- Returns --------------------------------------------------------
        - f_cutoff (int): Cutoff frequency.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    # 1. Scale the data safely (MUST be np.min to prevent negative data!)
    dist_min = np.min(distribution)
    distribution_shifted = distribution - dist_min
    x_min, x_max = np.min(x), np.max(x)
    y_max = np.max(distribution_shifted)
    x_scaled = (x - x_min) / (x_max - x_min)
    y_scaled = distribution_shifted / y_max
    if mean_filtered:
        y = sp.ndimage.uniform_filter(y_scaled)
    else:
        y = y_scaled
    if candidates:
        # 2. Find an initial guess
        optimal_window, optimal_polyorder = get_optimal_sg_params_sure(y, mode="both")
        y_scaled_inverted_curvature, maxima_idx_curv = find_hidden_shoulders_automatic(y, optimal_window, optimal_polyorder)
        maxima_idx_peaks = sp.signal.find_peaks(y)[0]
        maxima_idx = np.union1d(maxima_idx_peaks, maxima_idx_curv)#[maxima_idx_peaks, maxima_idx_curv][len(maxima_idx_curv) >= len(maxima_idx_peaks)]
    else:
        maxima_idx = sp.signal.find_peaks(y)[0]
    try:
        right_side_candidates = maxima_idx[maxima_idx>x0]
        top_3_array_idx, top_array_idx = peak_salience(y_scaled, right_side_candidates)
        mean_guesses = x_scaled[np.sort(top_3_array_idx)]
        if len(mean_guesses)==0:
            raise Exception
    except:
        prominences_inverted_curvature = sp.signal.peak_prominences(y_scaled_inverted_curvature, maxima_idx)[0]
        top_3_peak_indices_inverted_curvature = np.argsort(prominences_inverted_curvature)[-3:][::-1]
        top_3_array_idx_inverted_curvature = maxima_idx[top_3_peak_indices_inverted_curvature]
        top_3_array_idx_inverted_curvature = np.sort(top_3_array_idx_inverted_curvature)
        mean_guesses_inverted_curvature = x_scaled[top_3_array_idx_inverted_curvature]
        mean_guesses = mean_guesses_inverted_curvature* (x_max-x_min) + x_min
    # Flatnonzero expression means first salient next to x0
    f_cutoff = find_salient_valley(y_scaled, x0, top_3_array_idx[np.flatnonzero(top_3_array_idx>x0+1)[0]])[0]
    return f_cutoff

def find_carrier(y, fc, fzero_S):
    """Determines the radial carrier frequency component of the fringe pattern in the spatial frequency domain.
    --- Details --------------------------------------------------------
        Uses the peak salience of the linearly band-pass filtered frequency spectrum. 
    --- Args -----------------------------------------------------------
        - y (ndarray): 1D array containing the Radon transform under the angle of the carrier frequency component. 
        - fc (float): Cutoff frequency
        - fzero_S (int): Index of the radial origin of the spatial frequency domain 
    --- Returns --------------------------------------------------------
        - f0_S (int): Index of the carrier frequency component with respect to the zero index of the input array y.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    try:
        peaks_points = sp.signal.find_peaks(y)[0]
        peaks_of_interest = peaks_points[(fc+fzero_S<peaks_points)&(peaks_points<3*fc+fzero_S)]
        f0_S = peaks_of_interest[peak_salience(y, peaks_of_interest)[1][0]]
    except:
        return np.argmax(y)
    return f0_S

def find_hidden_shoulders_automatic(y_data, opt_win=5, opt_poly=3):
    """Finds peaks and shoulders using 2nd derivative and automatic Savitzky-Golay smoothing. 
    --- Details --------------------------------------------------------
        This is effective against low spatial frequencies and aliasing.
    --- Args -----------------------------------------------------------
        - y_data (ndarray): Trimodal distribuiton
        - opt_win=5 (uint): Optimal filter window.
        - opt_poly=3 (uint): Optical polynomial order.
    --- Returns --------------------------------------------------------
        - inverted_curvature (ndarray)
        - hidden_peaks (ndarray): Indices of the possibly hidden peaks of the unilateral trimodal distribution. 
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    # Automatically determine the best window size
    # Calculate the Second Derivative (Curvature) using sp.signal
    curvature = sp.signal.savgol_filter(y_data, window_length=opt_win, polyorder=opt_poly, deriv=2)/((1+sp.signal.savgol_filter(y_data, window_length=opt_win, polyorder=opt_poly, deriv=1)**2)**(3/2))
    # Invert the curvature so downward curves become positive peaks
    inverted_curvature = -curvature
    # Find peaks using sp.signal
    hidden_peaks, _ = sp.signal.find_peaks(np.maximum(inverted_curvature, 0), height=0)
    return inverted_curvature, hidden_peaks

def find_salient_valley(y, idx1, idx2):
    """Finds the representative valley between two peaks based on prominence.
    --- Details --------------------------------------------------------
        Uses the peak salience of the linearly band-pass filtered frequency spectrum. 
    --- Args -----------------------------------------------------------
        - y (array-like): The 1D signal array.
        - idx1, idx2 (int): The boundary indices defining the segment.
    --- Returns --------------------------------------------------------
        - valley_idx (int): Index of the valley.
        - y[valley_idx]
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    left, right = sorted((int(idx1), int(idx2)))
    segment = y[left + 1 : right]
    valleys, props = sp.signal.find_peaks(-(segment), prominence=0, width=0)
    if len(valleys) == 0:
        valley_idx = int((left + right) / 2)
        return valley_idx, y[valley_idx], None
    if len(valleys) < 5:
        valley_idx = int((left + right) / 2)
        return valley_idx, y[valley_idx], None
    top_3_array_idx, all_valleys = peak_salience(-segment, valleys)
    valley_local = all_valleys
    if len(valley_local) == 0:
        valley_idx = int((left + right) / 2)
        return valley_idx, y[valley_idx]
    else:
        valley_local = valley_local[0]
    if valley_local == 0:
        valley_idx = int((left + right) / 2)
        return valley_idx, y[valley_idx]
    valley_idx = int(left + valley_local + 1)
    return valley_idx, y[valley_idx]

def find_theta1(arr, axis=0):
    """Determines the fringe angle theta1 of a fringe image based on its the sinogram of its frequency sprectrum.
    --- Details --------------------------------------------------------
        This angle is usually the angle where the sinogram is at its maximum.
        However, it is also the angle with the sparsest data, which is more robust.
        This combines different sparsity metrics and treats them as probabilities to find the most probable theta1.
    --- Args -----------------------------------------------------------
        - arr (ndarray): Sinogram of the spatial frequency spectrum of a fringe image. 
        - axis (int): Radial axis of the sinogram. 
    --- Returns --------------------------------------------------------
        - target_idx (int): Predicted angle index for theta1.
        - combined_pdf (1d array): Probability densitity function of different combined sparsity metrics.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    y_data_hoyer = collapse_array_to_metric(arr, method="hoyer", axis=axis, clean_baseline=True)
    y_data_pq = collapse_array_to_metric(arr, method="pq", axis=axis, clean_baseline=True)
    y_data_gini = collapse_array_to_metric(arr, method="gini", axis=axis, clean_baseline=True)
    y_data_entropy = collapse_array_to_metric(arr, method="entropy", axis=axis, clean_baseline=True)
    combined_pdf = pdf(minmaxnorm(y_data_gini)*minmaxnorm(y_data_hoyer)*minmaxnorm(y_data_pq)*minmaxnorm(y_data_entropy))
    target_idx = np.argmax(combined_pdf)
    return target_idx, combined_pdf

def peak_salience(y, candidate_prominence_points):
    """Calculates the Gini coefficient. 
    --- Args -----------------------------------------------------------
        - x (array_like): Input data.
        - w=None (array_like): Weights for the values in x.
        - axis (int, optional): Axis along which the Gini coefficient is computed.
        - normalize (bool, optional): If True, apply the finite-sample
            correction n / (n - 1), where n is the number of values along
            axis. Without weights this makes the maximum exactly 1; with
            weights the result can exceed 1. Default is True.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    # 1. Get the first-order prominences of the candidate peaks
    prominences = sp.signal.peak_prominences(y, candidate_prominence_points)[0]
    # 2. Pad the prominences with 0 so edge peaks are evaluated correctly
    padded_prominences = np.pad(prominences, (1, 1), mode='constant', constant_values=0)
    # 3. Find the local maxima IN the prominence sequence
    padded_prom_peaks, _ = sp.signal.find_peaks(padded_prominences)
    # 4. Calculate the second-order prominences ("prominences of prominences")
    saliences = sp.signal.peak_prominences(padded_prominences, padded_prom_peaks)[0]
    # 5. Shift the peak indices back by 1 to remove the padding offset
    prom_peaks = padded_prom_peaks - 1
    # 6. Get the indices of the top 3 second-order prominences
    # (Slicing with [-3:] safely handles cases where fewer than 3 peaks exist)
    top_3_prom2_idx = np.argsort(saliences)[-3:][::-1]
    # 7. Map the top second-order peaks back to the original maxima_idx
    top_3_peak_indices = prom_peaks[top_3_prom2_idx]
    top_3_array_idx = candidate_prominence_points[top_3_peak_indices]
    return top_3_array_idx, candidate_prominence_points[prom_peaks[np.argsort(saliences)[:][::-1]]]

# ======================================================================
# SPARSITY METRICS TO FIND FRINGE DIRECTION THETA1 (HELPER FUNCTIONS)
# A group of functions to collapse (2d) data into their sparsity metric.
# Like Gini, Hoyer etc.
# Also one wrapper function to call every of the below and functions to
# determine a pseudo probability density as well as minmax normalization.
# ======================================================================

def collapse_by_gini(x, w=None, axis=0, normalize=True):
    """Calculates the Gini coefficient. 
    --- Args -----------------------------------------------------------
        - x (array_like): Input data.
        - w=None (array_like): Weights for the values in x.
        - axis (int, optional): Axis along which the Gini coefficient is computed.
        - normalize (bool, optional): If True, apply the finite-sample
            correction n / (n - 1), where n is the number of values along
            axis. Without weights this makes the maximum exactly 1; with
            weights the result can exceed 1. Default is True.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    x = np.asarray(x)
    n = x.shape[axis]
    if w is not None:
        w = np.asarray(w)
        # Broadcast weights to match x's shape
        w = np.broadcast_to(w, x.shape)
        # Sort along the specified axis
        sorted_indices = np.argsort(x, axis=axis)
        sorted_x = np.take_along_axis(x, sorted_indices, axis=axis)
        sorted_w = np.take_along_axis(w, sorted_indices, axis=axis)
        # Force float dtype to avoid overflows
        cumw = np.cumsum(sorted_w, axis=axis, dtype=float)
        cumxw = np.cumsum(sorted_x * sorted_w, axis=axis, dtype=float)
        # Create dynamic slices to handle the [1:] and [:-1] offset across ANY axis
        sl_1_end = [slice(None)] * x.ndim
        sl_start_n1 = [slice(None)] * x.ndim
        sl_1_end[axis] = slice(1, None)
        sl_start_n1[axis] = slice(None, -1)
        sl_1_end = tuple(sl_1_end)
        sl_start_n1 = tuple(sl_start_n1)
        num = np.sum(cumxw[sl_1_end] * cumw[sl_start_n1] - cumxw[sl_start_n1] * cumw[sl_1_end], axis=axis)
        den = np.take(cumxw, -1, axis=axis) * np.take(cumw, -1, axis=axis)
        g = num / den
    else:
        sorted_x = np.sort(x, axis=axis)
        cumx = np.cumsum(sorted_x, axis=axis, dtype=float)
        sum_cumx = np.sum(cumx, axis=axis)
        cumx_last = np.take(cumx, -1, axis=axis)
        g = (n + 1 - 2 * sum_cumx / cumx_last) / n
    # Apply the finite-sample correction if requested and valid
    if normalize and n > 1:
        g = g * (n / (n - 1))
    return g

def collapse_by_hoyer(arr, axis=0):
    """Calculates the true Hoyer Sparsity Measure. 
    --- Details --------------------------------------------------------
        Strictly bounded between 0 (completely flat) and 1 (perfectly collapsed).
    --- Args -----------------------------------------------------------
        - arr (ndarray): Input data.
        - axis (int, optional): Axis along which the Hoyer measure are computed. Default is 0.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    # 1. Number of samples
    n = arr.shape[axis]
    # 2. True Hoyer Formula
    sqrt_n = np.sqrt(n)
    hoyer = sqrt_n * (1 + collapse_by_pq_mean(arr, 1, 2, axis=axis)) / (sqrt_n - 1)
    return hoyer

def collapse_by_entropy(arr, axis=0):
    """Calculates Shannon Entropy..
    --- Args -----------------------------------------------------------
        - arr (ndarray): Input data.
        - axis (int, optional): Axis along which the entropy are computed. Default is 0.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    # 2. Normalize the column so it sums to 1 (creates a probability distribution)
    p = arr / np.sum(arr, axis=axis)
    # 3. Calculate Shannon Entropy: -sum(p * log(p))
    entropy = -np.sum(p * np.log(p), axis=axis)
    # 4. Invert it so the minimum (the tightest collapse) becomes a peak for the algorithm
    return np.max(entropy) - entropy  # To prevent negative values

def collapse_by_pq_mean(c, p=1, q=2, axis=0):
    """Calculates the generalized pq_mean ratio.
    --- Details --------------------------------------------------------
        If p or q is 0, it computes the L0 pseudo-norm (count of non-zero elements) instead of the generalized mean.
    --- Args -----------------------------------------------------------
        - c (array-like): Input data.
        - p (float): Power for the first generalized mean, or 0 for the L0 norm.
        - q (float): Power for the second generalized mean, or 0 for the L0 norm.
        - axis (int, optional): Axis along which the means are computed. Default is 0.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    c = np.asarray(c, dtype=float)
    # Calculate the p-mean part (or L0 pseudo-norm if p == 0)
    if p == 0:
        p_term = np.count_nonzero(c, axis=axis).astype(float)
    else:
        p_term = np.mean(c**p, axis=axis) ** (1/p)
    # Calculate the q-mean part (or inverse of L0 pseudo-norm if q == 0)
    if q == 0:
        counts = np.count_nonzero(c, axis=axis).astype(float)
        # Safely compute 1 / counts, returning np.inf where counts are 0
        q_term = np.divide(1.0, counts, out=np.full_like(counts, np.inf), where=counts!=0)
    else:
        q_term = np.mean(c**q, axis=axis) ** (-1/q)
    # Combine the terms with the leading minus sign
    return -(p_term * q_term)

def collapse_array_to_metric(arr, method="gini", axis=0, clean_baseline=True):
    """Wrapper function to calculate the sparsity of a dataset.
    --- Details --------------------------------------------------------
        There is not one universal metric to do that. This is to have a collection.
    --- Args -----------------------------------------------------------
        - arr (ndarray): Sinogram of the spatial frequency spectrum of a fringe image. 
        - method="gini" (string): Defines the particular sparsity metric.
        - axis (int): Axis to collapse.
        - clean_baseline=True (bool): Toggles subtraction of a baseline to prevent negative values.
    --- Returns --------------------------------------------------------
        - y_data (1d array): Sparsity metric calculated along the other axis.
    --- Notes ----------------------------------------------------------
        Based on the definitions described by G. Pastor et al., 2015 (withdrawn but still useful).
        https://doi.org/10.48550/arXiv.1501.05126
    """
    if clean_baseline:
        # 1. Clean the baseline and prevent negative values
        signal = np.maximum(0, arr - np.median(arr, axis=axis)) + 1e-12
    else: 
        signal = arr
    # --- Step 1: Physics-based 2D -> 1D Projection ---
    if method == 'kurtosis':
        y_data = collapse_by_pq_mean(signal, 4, 2, axis=axis)**4
    elif method == "l4norm":
        y_data = collapse_by_pq_mean(signal, 4, 0, axis=axis)**4
    elif method == "entropy":
        y_data = collapse_by_entropy(signal, axis=axis)
    elif method == "l2l1ratio":
        y_data = -collapse_by_pq_mean(signal, 2, 1, axis=axis)
    elif method == "hoyer":
        y_data = collapse_by_hoyer(signal, axis=axis)
    elif method == "gini":
        y_data = collapse_by_gini(signal, axis=axis)
    elif method == "pq":
        y_data = collapse_by_pq_mean(signal, 1, 2, axis=axis)
    elif method == "std":
        y_data = np.std(signal, axis=axis)
    elif method == "max":
        y_data = np.max(signal, axis=axis)
    else:
        y_data = signal
    return y_data

def minmaxnorm(x):
    """Min-max normalization of a function x"""
    return (x-np.min(x))/(np.max(x)-np.min(x))

def pdf(x):
    """Determines a pseudo probability (density) function x of a min-max-normalized function"""
    return x / np.sum(x)

# ======================================================================
# BAND-PASS FILTER FUNCTIONS
# A group of functions to define band-pass filters or their parameters.
# ======================================================================

def _circular_lowpass_fadeout(image, fc):
    """Circular low-pass filter with a cosine fading for smooth filtering. 
    --- Args -----------------------------------------------------------
        - image (2D array)
        - fc (int): Index of the cutoff frequency.
    --- Returns --------------------------------------------------------
        - L (1D array): Low-pass filter.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        The geometry can be derived from the analysis made by Takeda et al., 1983
        https://doi.org/10.1364/AO.22.003977
    """
    n, m = image.shape
    y = np.arange(n) - n // 2
    x = np.arange(m) - m // 2
    X, Y = np.meshgrid(x, y)
    # Radial distance from the center
    d = np.sqrt(X**2 + Y**2)
    width = fc / 3.0
    upper = fc
    lower = fc - width
    L = np.zeros_like(d, dtype=float)
    # Full pass
    L[d <= lower] = 1.0
    # Cosine fade
    mask = (d > lower) & (d < upper)
    L[mask] = 0.5 * (1 + np.cos(np.pi * (d[mask] - lower) / width))
    return L

def _ellipse_radius_direction(semi_major_axis, semi_minor_axis, theta_ellipse_rad, theta_dir_rad):
    """Helper function to find the radius of the ellipse in a specific direction."""
    r = semi_major_axis * semi_minor_axis / np.sqrt(
        (semi_minor_axis * np.cos(theta_ellipse_rad - theta_dir_rad))**2 +
        (semi_major_axis * np.sin(theta_ellipse_rad - theta_dir_rad))**2
    )
    return r

def equivalent_rectangle_width(data, x=None, axis=0):
    """Calculates the equivalent rectangle width for 2D data along a specified axis.
    --- Details --------------------------------------------------------
        The equivalent rectangle width of a curve is the area under the curve divided by its maximum height. 
    --- Args -----------------------------------------------------------
        - data (2D array): The 2D dataset (e.g., an image or matrix).
        - x (1D array, optional): The coordinates for the specified axis.
            If None, assumes a pixel spacing of 1.
        - axis (int): 0 to calculate down the columns (vertical profiles).
            1 to calculate across the rows (horizontal profiles).
    --- Returns --------------------------------------------------------
        - widths (1D array): The equivalent widths for each slice along the other axis.
    """
    # 1. Find the absolute maximum height for each slice along the axis
    max_vals = np.max(data, axis=axis)
    # 2. Calculate the area for each slice using trapezoidal integration
    if x is not None:
        area = np.trapz(data, x=x, axis=axis)
    else:
        area = np.trapz(data, dx=1, axis= axis)
    # 3. Calculate width while safely handling division by zero
    # If a slice is competely flat (max = 0), it forces the width to 0
    with np.errstate(divide="ignore", invalid="ignore"):
        widths = np.where(max_vals > 0, area / max_vals, 0)
    return widths

def get_optimal_integer_shift(f0, theta_rad):
    """Calculates the optimal discrete Cartesian shift from a 
        radial carrier frequency by testing all floor/ceil combinations 
        to find the closest Euclidean neighbor.
    --- Args -----------------------------------------------------------
        - f0 (float): The exact radial carrier frequency (in pixels).
        - theta_rad (float): The angle of the fringes in radians.
    --- Returns --------------------------------------------------------
        - (best_kx, best_ky) (tuple): The optimal integer pixel shifts.
        - (kx_true, ky_true) (tuple): The exact floating-point coordinates.
    """
    # 1. Convert radial (f0, theta) to true decimal Cartesian (kx, ky)
    kx_true = f0 * np.cos(theta_rad)
    ky_true = f0 * np.sin(theta_rad)
    # 2. Get the bounding grid coordinates (floor and ceil)
    kx_floor, kx_ceil = np.floor(kx_true), np.ceil(kx_true)
    ky_floor, ky_ceil = np.floor(ky_true), np.ceil(ky_true)
    # 3. Define the 4 possible integer corner combinations
    candidates = [
        (kx_floor, ky_floor), # floor, floor
        (kx_floor, ky_ceil),  # floor, ceil
        (kx_ceil, ky_floor),  # ceil, floor
        (kx_ceil, ky_ceil)    # ceil, ceil
    ]
    best_candidate = None
    min_vector_error = float('inf')
    # 4. Test each combination to find the lowest residual error
    for kx_int, ky_int in candidates:
        # Calculate Euclidean distance (magnitude of the error vector)
        # Minimizing this perfectly minimizes the resulting spatial phase slope
        error_magnitude = np.sqrt((kx_true - kx_int)**2 + (ky_true - ky_int)**2)
        if error_magnitude < min_vector_error:
            min_vector_error = error_magnitude
            best_candidate = (int(kx_int), int(ky_int))
    return best_candidate, (kx_true, ky_true)

def get_bounded_ellipse_points(f0_C, f_maj, f_min, theta_maj_rad_S, theta0_rad):
    """
    Calculates the bounded global max/min points of an offset ellipse,
    rescaling the semi-axes if the points violate the 4/3 or 2/3 bounds.
    """
    # 1. Get initial radius
    r = _ellipse_radius_direction(f_maj, f_min, theta_maj_rad_S, theta0_rad)
    # 2. Bounding & Rescaling Logic
    f0_mag = np.linalg.norm(f0_C)
    # Avoid division by zero if the center is exactly at the origin
    if f0_mag > 0:
        # These conditions can be derived from Takeda's 1983 FTP paper (-Equation (30))
        #if f1_max > 4*f0/3:
        #    f1_max = 4*f0/3
        #if f1_min < 2*f0/3:
        #    f1_min = 2*f0/3
        #if f1_min > 4*f0/3:
        #    f1_min = 4*f0/3
        #if f1_max < 2*f0/3:
        #   f1_max = 2*f0/3
        r_max_allowed = f0_mag / 3  # This is basically the summary
        if r > r_max_allowed:
            scale_factor = r_max_allowed / r
            # Rescale the semi-axes to maintain the aspect ratio
            f_maj *= scale_factor
            f_min *= scale_factor
            f_maj = np.maximum(f_maj, 3)
            f_min = np.maximum(f_min, 3)
            # Cap the radius to the new maximum
            r = r_max_allowed
    else:
        ValueError("No carrier frequency found.")
    # 3. If the largest part of the ellipse exceeds the bound, scale the whole shape
    if f_min > 2 * r_max_allowed:
        scale_factor = 2*r_max_allowed / f_min
        # Scale both axes to preserve the aspect ratio
        f_maj *= scale_factor
        f_min *= scale_factor
        f_maj = np.maximum(f_maj, 3)
        f_min = np.maximum(f_min, 3)
    # 3. Calculate local coordinates with your specific rounding logic
    f1_maxx_f0 = np.ceil(r * np.cos(theta0_rad))
    f1_maxy_f0 = np.ceil(r * np.sin(theta0_rad))
    f1_minx_f0 = np.floor(-r * np.cos(theta0_rad))
    f1_miny_f0 = np.floor(-r * np.sin(theta0_rad))
    f1_max_f0 = np.array((f1_maxx_f0, f1_maxy_f0))
    f1_min_f0 = np.array((f1_minx_f0, f1_miny_f0))
    # 4. Add center coordinates for the global position
    f1_max_C = f1_max_f0 + f0_C
    f1_min_C = f1_min_f0 + f0_C
    return f1_max_C, f1_min_C, f_maj, f_min

def _highpass_fadeout(image, fc, theta):
    """Linear high-pass filter with a cosine fading for smooth filtering. 
    --- Args -----------------------------------------------------------
        - image (2D array)
        - fc (int): Index of the cutoff frequency.
        - theta (float): Angle of the fringe wave number in radians.
    --- Returns --------------------------------------------------------
        - H (1D array): High-pass filter.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        The geometry can be derived from the analysis made by Takeda et al., 1983
        https://doi.org/10.1364/AO.22.003977, also see comments below
    """
    n, m = image.shape
    y = np.arange(n) - n // 2
    x = np.arange(m) - m // 2
    X, Y = np.meshgrid(x, y)
    # Coordinate along line normal
    d = Y * np.sin(theta) + X * np.cos(theta)
    # Derivation of the width below:
    # f1min > 2 * f0 / 3
    # and fc ~ f0 / 2
    # the width + fc should not be greater than f1min but large enough for a nice fadeout, so starting from fc and ending at f1min gives
    # width = (2/3 - 1/2) * f0 = f0 / 6 = fc / 3 
    width = fc / 3
    # Asymmetric bounds: transition starts at fc and ends at fc + width
    lower = fc
    upper = fc + width
    H = np.zeros_like(d, dtype=float)
    # 1. Everything below fc remains 0
    H[d < lower] = 0
    # 2. Everything above fc + width is fully passed
    H[d >= upper] = 1
    # 3. Cosine transition from 0 to 1
    mask = (d >= lower) & (d < upper)
    H[mask] = 0.5 * (1 - np.cos(np.pi * (d[mask] - lower) / width))
    return H

def _lowpass_fadeout(image, fc, theta):
    """Linear low-pass filter with a cosine fading for smooth filtering. 
    --- Args -----------------------------------------------------------
        - image (2D array)
        - fc (int): Index of the cutoff frequency.
        - theta (float): Angle of the fringe wave number in radians.
    --- Returns --------------------------------------------------------
        - L (1D array): Low-pass filter.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        The geometry can be derived from the analysis made by Takeda et al., 1983
        https://doi.org/10.1364/AO.22.003977, also see comments below
    """
    n, m = image.shape
    y = np.arange(n) - n // 2
    x = np.arange(m) - m // 2
    X, Y = np.meshgrid(x, y)
    # Coordinate along line normal
    d = Y * np.sin(theta) + X * np.cos(theta)
    # Derivation of the fc which should be inputted:
    # 4 * f0 / 3 = f0 + f0/3 > f1max 
    # and fcold ~ f0 / 2
    # so 2fcold + 2/3fcold = 8/3 fcold > f1max
    # so the f1max + width should be greater than f1max and large enough for a nice fadeout, so starting from f1max and giving it the same width as before gives
    # fcnew = f1max + width = 8/3 fcold + fcold/3 = 9 / 3 fcold
    # Same as arguing with f0 + fc = fcnew and f1max
    width = fc / 9 # which is = 3fcold / 9 =fcold/3, so same as bofore 
    # The transition now happens BELOW fc
    upper = fc
    lower = fc - width
    # 1. Initialize to zeros (guarantees everything above 'upper' is 0)
    L = np.zeros_like(d, dtype=float)
    # 2. Everything below 'lower' is fully passed
    L[d <= lower] = 1.0
    # 3. Cosine transition fading from 1 down to 0
    mask = (d > lower) & (d < upper)
    # At d = lower, this evaluates to 1.0
    # At d = upper, this evaluates to 0.0
    L[mask] = 0.5 * (1 + np.cos(np.pi * (d[mask] - lower) / width))
    return L

# ======================================================================
# RADON TRANSFORM PROCESSING FUNCTIONS FOR CONVENIENCE
# ======================================================================

def circular_mask_radon(image, h, w):
    """Applies a circular mask to an image, setting everything outside the inscribed circle to zero.
    --- Details --------------------------------------------------------
        Basically a low-pass filter in the spatial frequency domain.
    --- Args -----------------------------------------------------------
        - image (ndarray): nD image stack where the 2D slices are at the last dimensions. 
        - h, w (int): Size of the image. 
    --- Returns --------------------------------------------------------
        - masked_image (ndarray)
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    center_y, center_x = h // 2, w // 2
    # The radius is half of the shortest dimension
    radius = min(center_y, center_x)
    # Create a grid of coordinates
    Y, X = np.ogrid[:h, :w]
    # Calculate the distance of each pixel from the center
    dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    # Create a boolean mask where True is inside the circle
    mask = dist_from_center < radius - 1 
    # Copy the image to avoid modifying the original, then apply the mask
    masked_image = image.copy()
    masked_image[..., ~mask] = 0
    return masked_image

def mass_normalize_sinogram(sinogram, original_image):
    """Normalizes a forward Radon transform (RT) sinogram along every projection angle with respect to the l1 norm of its original image.
    --- Details --------------------------------------------------------
        skimage's RT adds more weight to the projections along the image diagonals due to the integral definition of the RT.
        But the integral of these projections of every angle should be the same as the absolute integral of an image is a constant.
        This function forces this. 
    --- Args -----------------------------------------------------------
        - sinogram (ndarray): 2D array containing the Radon transform of the original_image. 
        - original_image (ndarray): 2D image array.
    --- Returns --------------------------------------------------------
        - normalzed_sinogram (ndarray): Column normalzed sinogram.
    """
    # 1. Calculate the mass (sum) for each angle
    # skimage sinograms have shape (detector_bins, angles)
    # so we sum along axis=0 to get the mass per angle
    sinogram = np.subtract(sinogram, np.min(sinogram, axis=0))
    # Prevent division by zero if an angle is completely blank
    # 1. Find the absolute mathematical truth (the 2D DC component)
    true_mass = np.sum(original_image)
    # 2. Calculate the discrete mass of each projection
    mass_per_angle = np.sum(sinogram, axis=0)
    # 3. Force the projections to obey the continuous math
    scaling_factors = true_mass / mass_per_angle
    normalized_sinogram = sinogram * scaling_factors
    return normalized_sinogram

# ======================================================================
# Radon transform-based Fourier transform profilometry (RTFTP)
# ======================================================================

def rtftp_demodulation(I, average_image_processing=False):
    """RTFTP demodulation on fringe images.
    --- Args -----------------------------------------------------------
        - I (ndarray): Fringe image (stack of the form [Reference fringe image, object fringe images])
        - average_image_processing=False (bool): Toggles whether to perform the FTP with one bandpass filter based on an average or to perform it on each image individually 
    --- Returns --------------------------------------------------------
        - I_RTFTP (ndarray): AC component of the FTP-demodulated fringe image
        - I_DC_RTFTP (ndarray): DC component of the FTP-demodulated fringe image
        - f1_max_C: Outermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f1_min_C: Innermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f0_C (tuple): Coordinates of the carrier frequency component in the spatial frequency domain.
        - f_maj: Major axis of the elliptical band-pass filter
        - sigma: Standard deviation in x and y of the Gaussian blur on the elliptical band-pass filter to mitigate the Gibbs effect.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        Builds upon the original Fourier transform prorfilometry by Takeda et al., 1982/1983
        https://doi.org/10.1364/JOSA.72.000156
        https://doi.org/10.1364/AO.22.003977
    """
    I_shape = I.shape
    if len(I_shape) == 3:
        plns, rows, cols = I_shape
    elif len(I_shape) == 2:
        rows, cols = I_shape
    # Fourier transform of fringe image
    #I = force_odd_dimensions(I)
    #I_flat = I*np.outer(sp.signal.windows.flattop(rows), sp.signal.windows.flattop(cols))
    i_fft = circular_mask_radon(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(I), norm="ortho")), rows, cols)
    if average_image_processing:
        I_fft = np.sqrt(np.mean(np.abs(i_fft)**2, axis=0))
    else:
        I_fft = i_fft
    # Zero frequency in cartesian coordinates with respect to the image origin E
    fzeroy_E, fzerox_E = rows // 2, cols // 2
    I_fft_psd = np.abs(I_fft)**2
    # I_fft_abs = np.abs(I_fft)
    # Highpass filtering
    # Radon transform of Fourier-transformed fringe image
    Np = max((rows, cols))
    num_angles = int(np.ceil((np.pi / 2) * Np))
    x = np.linspace(-1, 1, Np)
    X, Y = np.meshgrid(x, x)
    theta = np.linspace(0, 180, num_angles, endpoint=True)
    # The Radon transform angle in skimage is interpreted as the object rotating in a mathematically positive sense.
    # This framework interprets it as the projection axis rotating in a mathematically positive sense, which is why the array entries are flipped [::-1, ::-1].
    R_I_fft_psd = mass_normalize_sinogram(skimage.transform.radon(I_fft_psd, theta=theta), I_fft_psd)[::-1,::-1]
    f_S = np.arange(len(R_I_fft_psd))
    # Zero spectrum frequency with respect to image origin of the sinogram S
    theta1_deg_idx, pdf = find_theta1(R_I_fft_psd)
    theta1_deg = theta[theta1_deg_idx]
    fzero_S = np.argmax(R_I_fft_psd[:,theta1_deg_idx])
    # Zero spectrum frequency with respect to image origin of the sinogram S
    # The subscript S is to indicate that the nrows in the sinogram does not correspond to the diagonal width of the Fourier-transformed fringe image
    # Angle of anchor point in sinogram is theta_0
    # Angle of column of interest is theta_1
    theta0_deg = (theta1_deg - 90) % 180
    theta0_deg_idx = np.argmin(np.abs(theta - theta0_deg))
    col_of_interest = R_I_fft_psd[:, theta0_deg_idx]
    # Fit gaussians to the bands in the sinogram at theta_1 to find the cutoff frequency
    f_cutoff = _cutoff_frequency(col_of_interest, f_S, fzero_S)
    fc_S = int(np.round(f_cutoff))
    # Magnitude of the cutoff frequency 
    fc = abs(fc_S - fzero_S)  # Sometime the fitting algorithm finds negative frequencies...
    # Create the mask
    #theta1_rad = np.deg2rad(theta1_deg)
    theta0_rad = np.deg2rad(theta0_deg)
    # Determine the highpass filter H
    H = _highpass_fadeout(I_fft, fc, theta0_rad)
    # Apply the mask to I_fft_norm_filt
    I_fft_hpfilt = np.multiply(I_fft, H)
    # Bandpass filtering
    # Perform a Radon transform on the remaining carrier frequency component
    R_I_fft_psd_hpfilt = mass_normalize_sinogram(skimage.transform.radon(np.abs(I_fft_hpfilt)**2, theta=theta), np.abs(I_fft_hpfilt)**2)[::-1,::-1]
    # Determine the carrier frequency
    # This can also be done when finding the cutoff frequency.
    f0_S = find_carrier(R_I_fft_psd_hpfilt[:, theta0_deg_idx], fc, fzero_S)
    f0 = np.abs(f0_S - fzero_S)
    f0x_E = np.round(((f0 * np.cos(theta0_rad))) + fzerox_E)
    f0y_E = np.round(((f0 * np.sin(theta0_rad))) + fzeroy_E)
    f0_E = (int(f0x_E), int(f0y_E))
    f0_C = np.array((f0x_E - fzerox_E, f0y_E - fzeroy_E))
    L = _lowpass_fadeout(I_fft, np.maximum(3*fc, 4/3*f0+f0/6), theta0_rad)
    I_fft_hplpfilt = np.multiply(I_fft_hpfilt, L)
    # Determine ellipse parameters
    R_I_fft_abs_hplpfilt = mass_normalize_sinogram(skimage.transform.radon(np.abs(I_fft_hplpfilt), theta=theta), np.abs(I_fft_hplpfilt))[::-1,::-1]
    f_theta = equivalent_rectangle_width(R_I_fft_abs_hplpfilt, f_S)*3/2
    theta_min_deg_S_idx = np.argmin(f_theta)
    theta_min_deg_S = theta[theta_min_deg_S_idx]
    theta_maj_deg_S = int((theta_min_deg_S-90)%180)
    theta_maj_rad_S = np.deg2rad(theta_maj_deg_S)
    # theta_min_rad_S = np.deg2rad(theta_min_deg_S)
    theta_maj_deg_S_idx = np.argmin(np.abs(theta - theta_maj_deg_S))
    f_maj = np.maximum(f_theta[theta_maj_deg_S_idx], 0.5)
    f_min = np.maximum(f_theta[theta_min_deg_S_idx], 0.5)
    f1_max_C, f1_min_C, f_maj, f_min = get_bounded_ellipse_points(f0_C, f_maj, f_min, theta_maj_rad_S, theta0_rad)
    # f_majx_f0 = np.round(f_maj * np.cos(theta_maj_rad_S))
    # f_majy_f0 = np.round(f_maj * np.sin(theta_maj_rad_S))
    # f_maj_f0 = np.array((f_majx_f0, f_majy_f0))
    # f_maj_C = np.array(f_maj_f0) + f0_C
    # amp_c = np.max(R_I_fft_abs_hplpfilt[:, theta0_deg_idx])
    # mean_c = f0_S
    # Elliptical bandpass filter B
    B = np.zeros_like(H).astype(np.uint8)  # dtype for opencv
    startAngle, endAngle, color, thickness = 0, 360, 1, -1
    axesLength = (np.ceil(f_maj).astype(int), np.ceil(f_min).astype(int))
    cv2.ellipse(B, f0_E, axesLength, theta_maj_deg_S, startAngle, endAngle, color, thickness)
    # Blur the ellipse with Gaussian blurring to mitigate the Gibbs effect rounded to the nearest next odd integer but at least 3
    rx = _ellipse_radius_direction(f_maj, f_min, theta_maj_rad_S, 0)
    ry = _ellipse_radius_direction(f_maj, f_min, theta_maj_rad_S, np.pi/2)
    gaussian_window = (max(3, int(np.ceil(2*rx)) | 1), max(3, int(np.ceil(2*ry)) | 1))
    # The interpretation design of the standard deviation is the following: The width of the gaussian window is interpreted as either the FWHM [2*np.sqrt(2*np.log(2))] or the effective width [np.sqrt(2*np.pi)], then a normalization factor to mitigate the Gibbs effect follows automatically
    sigma_x = max(1/3, gaussian_window[0]/(np.sqrt(2*np.pi)*3))
    sigma_y = max(1/3, gaussian_window[1]/(np.sqrt(2*np.pi)*3))
    sigma = (sigma_x, sigma_y)
    B = cv2.GaussianBlur(B.astype(np.float64), gaussian_window, sigmaX=sigma_x, sigmaY=sigma_y)
    CL = _circular_lowpass_fadeout(I_fft, f_min)
    CL = cv2.GaussianBlur(CL.astype(np.float64), gaussian_window, sigmaX=sigma_x, sigmaY=sigma_y)
    I_fft_bpfilt = np.multiply(np.multiply(np.multiply(circular_mask_radon(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(I), norm="ortho")), rows, cols), H), L), B)  # This operation is performed on the original fft because the others are not relevant anymore
    I_fft_DC = np.multiply(circular_mask_radon(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(I), norm="ortho")), rows, cols), CL)
    # Calculate the displacement needed to move the center of the ellipse to the center of the original image
    displacement_xy, _ = get_optimal_integer_shift(f0, theta0_rad)
    displacement_x = -displacement_xy[0]
    displacement_y = -displacement_xy[1]
    # Shift the masked ellipse to the center using np.roll
    I_fft_filt_roi = np.roll(I_fft_bpfilt, (displacement_y, displacement_x), axis=(-2, -1))
    array_shape = np.shape(I_fft_filt_roi)
    if np.array_equal(I_shape, array_shape):
        I_fft_filt = I_fft_filt_roi
    else:
        I_fft_filt = np.pad(I_fft_filt_roi, ((0, 0), (0, I_shape[-2] - array_shape[-2]), (0, I_shape[-1] - array_shape[-1])), "constant")
    I_RTFTP = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I_fft_filt), norm="ortho"))
    I_DC_RTFTP = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(I_fft_DC), norm="ortho")))
    return I_RTFTP, I_DC_RTFTP, f1_max_C, f1_min_C, f0_C, f_maj, sigma

def rtftp(fringe_image, multiprocessing=False, average_image_processing=False, correct=False, unwrap_method="pritt"):
    """Wrapper function to call the RTFTP demodulation on image stacks.
    --- Args -----------------------------------------------------------
        - fringe_image (ndarray): Image stack of the form [Reference fringe image, object fringe images]
        - multiprocessing=False (bool): Toggle CPU multiprocessing for acceleration
        - average_image_processing=False (bool): Toggles whether to perform the FTP with one bandpass filter based on an average or to perform it on each image individually 
        - correct=True (bool): Toggle slope and offset correction of the resulting phase images
        - unwrap_method="pritt" (str): Unwrapping method, one of "lei", "herraez", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza <num iter>"
    --- Returns --------------------------------------------------------
        - I_RTFTP (ndarray): AC component of the FTP-demodulated fringe image
        - I_DC_RTFTP (ndarray): DC component of the FTP-demodulated fringe image
        - unwrap_diff_RTFTP (ndarray): Relative unwrapped phase of the FTP-demodulated fringe image
        - f1_max_C: Outermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f1_min_C: Innermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f0_C (tuple): Coordinates of the carrier frequency component in the spatial frequency domain.
        - f_maj: Major axis of the elliptical band-pass filter
        - sigma: Standard deviation in x and y of the Gaussian blur on the elliptical band-pass filter to mitigate the Gibbs effect.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    if multiprocessing and not average_image_processing:
        rtftp_demodulation_multiprocess = ray.remote(rtftp_demodulation)
        # Distribute the work across multiple workers
        runs = len(fringe_image)
        future_to_idx = {}
        futures = []           
        results_ftp = [None] * runs
        for p in range(runs):
            f = rtftp_demodulation_multiprocess.remote(fringe_image[p])
            futures.append(f)
            future_to_idx[f] = p
        resources = ray.cluster_resources()
        num_cpus = resources.get("CPU", 1)
        while futures:
            returns = min(num_cpus, len(futures))
            done, futures = ray.wait(futures, num_returns=returns)
            for f in done:
                results = ray.get(f)
                p = future_to_idx[f]
                results_ftp[p] = results
        I_RTFTP, I_DC_RTFTP, f1_max_C, f1_min_C, f0_C, f_maj, sigma = zip(*results_ftp)
        I_RTFTP = np.stack(I_RTFTP, axis=0)
        I_DC_RTFTP = np.stack(I_DC_RTFTP)
        f1_max_C = np.stack(f1_max_C, axis=0)
        f1_min_C = np.stack(f1_min_C, axis=0)
        f0_C = np.stack(f0_C, axis=0)
        f_maj = np.stack(f_maj, axis=0)
        sigma = np.stack(sigma, axis=0)
    else:
        I_RTFTP = []
        I_DC_RTFTP = []
        f1_max_C = []
        f1_min_C = []
        f0_C = []
        f_maj = []
        sigma = []
        if average_image_processing:
            I_RTFTP, I_DC_RTFTP, f1max_C, f1min_C, f0, fmaj, sig = rtftp_demodulation(fringe_image, average_image_processing)
            f1_max_C.extend([f1max_C]*len(fringe_image))
            f1_min_C.extend([f1min_C]*len(fringe_image))
            f0_C.extend([f0]*len(fringe_image))
            f_maj.extend([fmaj]*len(fringe_image))
            sigma.extend([sig]*len(fringe_image))
        else:
            t0_rtftp = time.perf_counter()
            for p in range(len(fringe_image)):
                I, IDC_RTFTP, f1max_C, f1min_C, f0, fmaj, sig = rtftp_demodulation(fringe_image[p])
                I_RTFTP.append(I)
                I_DC_RTFTP.append(IDC_RTFTP)
                f1_max_C.append(f1max_C)
                f1_min_C.append(f1min_C)
                f0_C.append(f0)
                f_maj.append(fmaj)
                sigma.append(sig)
            t1_rtftp = time.perf_counter()
            print("Processing time RTFTP in s:", t1_rtftp-t0_rtftp)
        I_RTFTP = np.array(I_RTFTP)
        I_DC_RTFTP = np.array(I_DC_RTFTP)
        f1_max_C = np.array(f1_max_C)
        f1_min_C = np.array(f1_min_C)
        f0_C = np.array(f0_C)
        f_maj = np.array(f_maj)
        sigma = np.array(sigma)
    phase_RTFTP = np.angle(I_RTFTP)
    unwrap_diff_RTFTP = relative_phase(phase_RTFTP, unwrap_method=unwrap_method, correct=correct)
    return I_RTFTP, I_DC_RTFTP, unwrap_diff_RTFTP, f1_max_C, f1_min_C, f0_C, f_maj, sigma
