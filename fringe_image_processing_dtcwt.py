import copy
import time

import cv2
import dtcwt
import numpy as np
import ray
import scipy as sp
import skimage

from fipa_plots import plot_dtcwt_levels
from fringe_image_processing_utils import (
    _get_unwrappable_phase,
    _riesz_transform,
    relative_phase,
)

plotting = 0

# ======================================================================
# DTCWT BIAS REMOVAL
# ======================================================================
def _adaptive_bias_removal_denoising(I, l_min, l_max, sigma_noise, stds_norm, version=2012, GV=None):   
    """Enhancement of fringe patterns using bias removal and denoising.
    --- Details --------------------------------------------------------
        Bias is estimated in the complex dtcwt domain using methods from the 2012 and 2013 papers.
        Denoising is performed using a bilateral filter.
    --- Args ----------------------------------------------------------
        I (np.ndarray): Input normalized image to be enhanced.
        l_min (int): Minimum subband containing fringe energy.
        l_max (int): Maximum subband containing fringe energy.
        sigma_noise (float): Estimated image noise.
        version : int, optional
            Either 2012 or 2013 method variation for bias removal.
    --- Returns --------------------------------------------------------
        I_hat (np.ndarray): Final enhanced image (Bias and Noise free).
        r_hat (np.ndarray): Estimated bias. 
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        Builds upon the original DTCWT bias removal by Ng et al., 2012/2013
        https://doi.org/10.1364/AO.51.005909
        https://doi.org/10.1109/ISCAS.2013.6571950
    """
    # perform DTCWT on original image 
    cv2.setNumThreads(0)
    I_w, transform = _dtcwt_transform(I) 
    # Bias removal 
    library_dependent_correction_factor = 0.25  # This applies to the dtcwt library and was determined empirically that it diminishes the standard deviation by 1/2 an its real and imaginary parts. Ng et al. use a factor of 2 according to their formulae
    sigma_squared = library_dependent_correction_factor * (sigma_noise ** 2)  # Estimated image noise according to the method of Rank et al.
    mu = np.sqrt(sigma_squared * np.pi / 2)  # Inline equation in 2012/2013.
    std = np.sqrt((4 - np.pi) * sigma_squared / 2)  # Inline equation in 2012/2013.
    lambda_nn = mu + 3 * std  # Equation (10) in the 2012 paper / Equation (11) in the 2013 paper.
    coeffs = copy.deepcopy(I_w)
    stdr = _sigma_R(I, sigma_noise, GV=GV)
    for l, highpass in enumerate(I_w.highpasses):
        for orientation in range(6):  # 6 orientations in DTCWT
            I_w_l = highpass[:, :, orientation]
            I_w_l_abs = np.abs(I_w_l)
            I_w_l_abs_squared = I_w_l_abs ** 2  # Equation (5) in the 2012 paper / Equation (6) in the 2013 paper.
            phase = np.angle(I_w_l)
            med_I_w_l_abs = _fast_iawmf_vectorized(I_w_l_abs)
            f_w_l_abs_squared = np.maximum(med_I_w_l_abs ** 2 - 2 * sigma_squared, 0)  # Equation (11) in the 2012 paper / Equation (7) in the 2013 paper.
            if l not in np.arange(l_min-1, l_max):  # Subband does not contain fringe energy (-1 because of Python indexing)
                if version==2012:  # For some reason, the description of dealing with subbands not containing significant fringe energy is different in the 2012 paper than in the 2013 paper. The 2013 paper performs better, though.
                    I_w_l_tilde = np.maximum(I_w_l_abs - lambda_nn, 0)  # Equation (9) in the 2012 paper.
                    I_w_l_hat_abs = I_w_l_tilde
                else:  # Should be version 2013 but at least one version should be chosen if it is not 2012...
                    I_w_l_tilde = np.zeros_like(I_w_l)
                    I_w_l_hat_abs = np.zeros_like(I_w_l_tilde)
                    stds = max(5/(3*2*np.sqrt(2*np.log(2))), stds_norm * np.linalg.norm(I_w_l_abs.shape))
                    print("Starting denoising")
                    # 1. Ensure the image is not None
                    if I_w_l_abs is None:
                        raise ValueError("Input image is None!")
                    # 2. Ensure the image contains data
                    if I_w_l_abs.size == 0:
                        raise ValueError("Input image is empty!")
                    # 3. Ensure the array is contiguous in memory (crucial for C++ bindings)
                    if not I_w_l_abs.flags['C_CONTIGUOUS']:
                        I_w_l_abs = np.ascontiguousarray(I_w_l_abs)
                    r_w_l_hat_abs = skimage.restoration.denoise_bilateral(I_w_l_abs, sigma_spatial=stds, sigma_color=stdr, mode='reflect')
                    print("Denoising successful")
            else:  # Subband contains fringe energy
                std_fn = np.sqrt(4 * sigma_squared * f_w_l_abs_squared)  # Inline equation in the 2013 paper.
                lambda_fn = 3 * std_fn  # Equation (12) in the 2013 paper.
                lambda_n = np.maximum(lambda_nn, lambda_fn)  # Equation (13) in the 2013 paper.
                r_w_l_tilde_abs = np.maximum(np.sqrt(np.maximum(I_w_l_abs_squared - f_w_l_abs_squared, 0)) - lambda_n, 0)  # Equation (10) in the 2013 paper.
                r_w_l_tilde = r_w_l_tilde_abs * np.exp(1j * phase)  # Equation (14) in the 2013 paper.
                I_w_l_tilde_abs = _fast_iawmf_vectorized(np.abs(I_w_l - r_w_l_tilde))  # Adapted to Euquation (3) in the 2012 paper. (Should be median_filter(np.abs(I_w_l - bias_wavelet_coefficient), size=3) according to Equation (15) in the 2013 paper. The procedure is different than from 2012 and it does not quite work as it should and furthermore it is mathematically inconsistent with Equation (3) in the 2013 paper if strictly viewed.)
                #I_w_l_tilde = I_w_l_tilde_abs * np.exp(1j * phase)
                if sigma_noise == 0:
                    I_w_l_hat_abs = I_w_l_tilde_abs
                    r_w_l_hat_abs = r_w_l_tilde_abs
                else:
                    stds = max(5/(3*2*np.sqrt(2*np.log(2))), stds_norm * np.linalg.norm(I_w_l_tilde_abs.shape))
                    I_w_l_hat_abs = skimage.restoration.denoise_bilateral(I_w_l_tilde_abs, sigma_spatial=stds, sigma_color=stdr, mode='reflect')
                    r_w_l_hat_abs = skimage.restoration.denoise_bilateral(r_w_l_tilde_abs, sigma_spatial=stds, sigma_color=stdr, mode='reflect')
                    # Artificial Exception Trigger
                    if np.isnan(I_w_l_hat_abs).any():
                        I_w_l_hat_abs = I_w_l_tilde_abs
            # Perform DTCWT on Bias_free_image 
            # Denoising with Bilateralfilter
            I_w_l_hat = I_w_l_hat_abs * np.exp(1j * phase)
            r_w_l_hat = r_w_l_hat_abs * np.exp(1j * phase)
            coeffs.highpasses[l][:, :, orientation] = I_w_l_hat  # Equation (13) in the 2012 paper.
            I_w.highpasses[l][:, :, orientation] = r_w_l_hat
    coeffs.lowpass = 0 * coeffs.lowpass
    if plotting:
        plot_dtcwt_levels(I_w)
        plot_dtcwt_levels(coeffs)
    I_hat = transform.inverse(coeffs)  # Noise and Bias free image
    r_hat = transform.inverse (I_w)
    return I_hat.real, r_hat

# ======================================================================
# DTCWT BIS REMOVAL HELPER FUNCTIONS
# They focus on the DTCWT aspect of the algorithm
# ======================================================================

def _dtcwt_transform(image):
    """Perform the forward Dual-Tree Complex Wavelet Transform (DTCWT) on a 2D image.
    --- Details --------------------------------------------------------
        The number of decomposition levels is automatically chosen up to the last level based on the image dimension.
    --- Args -----------------------------------------------------------
        - image (np.ndarray): Input 2D image (grayscale).
    --- Returns --------------------------------------------------------
        coeffs (pyramid): DTCWT coefficients of the multiscale image pyramid
        transform: DTCWT transform object to later perform an inverse transform. 
    """
    transform = dtcwt.numpy.Transform2d()
    # Number of levels are the number of subsamplings until a pixel size of one (or next to one) is achieved 
    coeffs = transform.forward(image, nlevels=np.floor(np.log2(np.min(image.shape))).astype("uint8"))
    return coeffs, transform

def _fringe_energy_subbands(f0, fs, f1_max, f1_min):
    """Calculate the DTCWT subband range expected to contain fringe energy.
    --- Details --------------------------------------------------------
        The range is derived from the carrier frequency and the phase gradient bounds.
    --- Args -----------------------------------------------------------
        - f0 (float): Normalized carrier frequency of the fringe pattern.
        - fs (float): Sampling frequency, typically 1.0 for normalized images.
        - dphi_dx_max (float): Maximum local phase gradient (spatial frequency).
        - dphi_dx_min (float): Minimum local phase gradient (spatial frequency).
        - norm_size (float): Image diagonal length, used for normalization.
    --- Returns --------------------------------------------------------
        l_min, l_max (ints): The minimum and maximum DTCWT
            subband index expected to contain fringe energy.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        Formula descrived by Ng et al., 2012 but is adjusted to contain only information from the spatial frequency domain.
        https://doi.org/10.1364/AO.51.005909
        Information from the spatial frequency domain according to Takeda et al.: https://doi.org/10.1364/AO.22.003977 
        (also nsee commented code below)
    """
    #if np.abs(f1_max_C) < f0 or np.abs(f1_min_C) > f0:  
    #    # This proved to be robust in cases of wrongly estimated carrier frequencies.
    #    # Which happens with low quality fringe images quite a lot.
    #    f0 = np.mean([f1_max_C, f1_min_C])
    # These conditions can be derived from Takeda's 1983 FTP paper (-Equation (30))
    #if f1_max > 4*f0/3:
    #    f1_max = 4*f0/3
    #if f1_min < 2*f0/3:
    #    f1_min = 2*f0/3
    #if f1_min > 4*f0/3:
    #    f1_min = 4*f0/3
    #if f1_max < 2*f0/3:
    #    f1_max = 2*f0/3
    # Calculate l_min and l_max
    l_min = max(1, int(np.floor(np.log2(fs / f1_max))))
    l_max = max(l_min, int(np.ceil(np.log2(fs / f1_min) - 1)))
    print("l_min, l_max:", l_min, l_max)
    return l_min, l_max

def _fringe_energy_subbands_old(f0, fs, dphi_dx_max, dphi_dx_min):
    """Calculate the DTCWT subband range expected to contain fringe energy.
    --- Details --------------------------------------------------------
        The range is derived from the carrier frequency and the phase gradient bounds.
    --- Args -----------------------------------------------------------
        - f0 (float): Normalized carrier frequency of the fringe pattern.
        - fs (float): Sampling frequency, typically 1.0 for normalized images.
        - dphi_dx_max (float): Maximum local phase gradient (spatial frequency).
        - dphi_dx_min (float): Minimum local phase gradient (spatial frequency).
        - norm_size (float): Image diagonal length, used for normalization.
    --- Returns --------------------------------------------------------
        l_min, l_max (ints): Rhe minimum and maximum DTCWT
            subband index expected to contain fringe energy.
    --- Notes ----------------------------------------------------------
        Formula descrived by Ng et al., 2012. Left in its original form.
        https://doi.org/10.1364/AO.51.005909
    """
    # Calculate l_min and l_max
    l_min = max(1, int(np.floor(np.log2(fs / (f0 + (dphi_dx_max / (2 * np.pi)))))))
    l_max = max(l_min, int(np.ceil(np.log2(fs / (f0 + (dphi_dx_min / (2 * np.pi)))) - 1)))
    print("l_min, l_max:", l_min, l_max)
    return l_min, l_max

def _normalize_frequency(f0, sizex, sizey):
    f0_x, f0_y = f0
    # Divide by sampling frequency (in pixel coordinates) for normalization
    fzeroy_E, fzerox_E = sizey, sizex  
    f0_x_norm = f0_x / fzerox_E
    f0_y_norm = f0_y / fzeroy_E
    # Calculate f0_norm
    f0_norm = np.sqrt(f0_x_norm ** 2 + f0_y_norm ** 2)
    return f0_norm

# ======================================================================
# DTCWT BIAS REMOVAL HELPER FUNCTIONS
# They focus on the bilateral and median filtering aspects of the algorithm
# ======================================================================

def _dtype_range(img):
    """Automatic determination of GV for the function of _sigma_R"""
    dt = img.dtype
    # 1. Standard Integer Handling
    if np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        return float(info.max - info.min)
    # 2. Float Handling (Heuristic Guessing)
    if np.issubdtype(dt, np.floating):
        # We only check the max once to decide the scale
        current_max = np.max(img)
        if current_max <= 1.001:
            return 1.0      # Scale is 0 to 1
        elif current_max <= 255.001:
            return 255.0    # Scale is 8-bit (0 to 255)
        elif current_max <= 1023.001:
            return 1023.0   # Scale is 10-bit (0 to 1023)
        else:
            # Fallback for HDR or larger scales
            return current_max 
    return 1.0

def _sigma_R(img, sigma_noise, GV=None):
    """Range paramter for bilateral filtering.
    --- Args -----------------------------------------------------------
        - img (ndarray)
        - sigma_noise (float): Gaussian noise level in the image.
        -GV=None (num): Expected fringeimage intensity value range. 1 for normalized images, 255 for uint8 images etc.
            Is determined automatically if None.   
    --- Returns --------------------------------------------------------
        stdR (float): Range parameter
    --- Notes ----------------------------------------------------------
        Formula described by Gabiger-Rose et al., 2011
        https://doi.org/10.1109/iecon.2011.6120053
    """
    if GV is None:
        R_auto = 1 + np.exp(12 * sigma_noise / _dtype_range(img))
    else:
        R_auto = 1 + np.exp(12 * sigma_noise / GV)
    stdR = R_auto * sigma_noise
    return stdR[0]

def _fast_iawmf_vectorized(image, s_max=7, smoothing_kernel_size=3):
    """Vectorized implementation of the Improved Adaptive Weighted Median Filter.
    --- Args -----------------------------------------------------------
        - image (ndarray)
        - s_max=7 (int): Largest window size in pixels, at least 3.
            Even values are rounded up to the next odd size.
        - smoothing_kernel_size=3 (int): Window size in pixels of
            the final mean filter, 1 turns it off. Default value is set because
            the paper says that it must only be at least 3.
    --- Returns --------------------------------------------------------
        final_output (ndarray): Median filtered image.
    --- Notes ----------------------------------------------------------
        Algorithm described by Song et al., 2019
        https://doi.org/10.1088/1742-6596/1187/4/042107
    """
    img = image.astype(np.float64)
    adaptive_output = np.empty_like(img)
    # Mask to keep track of which pixels have been successfully filtered
    processed = np.zeros(img.shape, dtype=bool)
    # Iterate through window sizes: 3, 5, 7... up to s_max
    for s in range(3, s_max + 2, 2):
        if processed.all():
            break
        # Compute local stats for the entire image at window size 's'.
        # mode='nearest' is functionally identical to np.pad(mode='edge')
        Z_min = sp.ndimage.minimum_filter(img, size=s, mode='nearest')
        Z_max = sp.ndimage.maximum_filter(img, size=s, mode='nearest')
        Z_med = sp.ndimage.median_filter(img, size=s, mode='nearest')
        Z_mean = sp.ndimage.uniform_filter(img, size=s, mode='nearest')
        # Level 1: Is the median value NOT an extreme (noise)?
        valid_median = (Z_med > Z_min) & (Z_med < Z_max)
        # We only act on pixels that have a valid median AND haven't been processed
        active_pixels = valid_median & ~processed
        # Level 2: Is the center pixel NOT an extreme (noise)?
        valid_pixel = (img > Z_min) & (img < Z_max)
        # Condition A: Not noise. Keep original pixel.
        keep_mask = active_pixels & valid_pixel
        adaptive_output[keep_mask] = img[keep_mask]
        # Condition B: Noise detected. Replace with mean.
        replace_mask = active_pixels & ~valid_pixel
        adaptive_output[replace_mask] = Z_mean[replace_mask]
        # Mark these pixels as processed so we ignore them in larger windows
        processed |= active_pixels
    # If any pixels never found a valid median up to s_max,
    # replace them with the mean of the maximum window size.
    unprocessed = ~processed
    if unprocessed.any():
        adaptive_output[unprocessed] = Z_mean[unprocessed]
    # Final Smoothing Step
    final_output = sp.ndimage.uniform_filter(adaptive_output, size=smoothing_kernel_size, mode='nearest')
    return final_output

# ======================================================================
# FUNCTIONS FOR HISTOGRAM-BASED IMAGE NOISE VARIANCE ESTIMATION
# BY K. RANK ET AL., 1999
# THE UNOPTIMIZED VARIATIONS AND
# THE OPTIMIZED VERSIONS ARE EQUVALENT BUT THE LATTER IS MORE EFFICIENT.
# main function is _noise_variance_estimation. Left out the
# docstrings for the remaining functions because it is well-described in
# the paper there.
# ======================================================================
def _compute_histogram(y2, kmax, K=1, alpha=1):
    L = 2 * K + 1  # Inline equation before -Equation (4)
    N_L = L ** 2  # Inline equation before -Equation (4)
    k = np.arange(0, kmax)
    # Equation (4) can be easily implemented with a convolution
    convolution_window = np.ones((L,L))
    mu = 1 / N_L * sp.signal.convolve2d(y2, convolution_window, "valid")  # -Equation (5)
    sigma_squared = 1 / (N_L - 1) * (sp.signal.convolve2d(y2 ** 2, convolution_window, "valid") - N_L * mu ** 2)  # -Equation (4)
    sigma_squared = np.maximum(sigma_squared, 0)  # To counteract numerical noise. By definition this number can never be smaller than 0. 
    sigma = np.sqrt(sigma_squared).flatten()[:, np.newaxis]
    alpha_opt = _optimize_histogram(alpha, sigma, kmax)
    h_k = _hk(alpha_opt, sigma, kmax)
    return h_k, k, alpha_opt

def _cosine_fadeout_function(k, s_l, beta):
    cond1 = k <= s_l
    cond2 = (s_l < k) & (k < beta * s_l)
    # cond3 = k >= beta * s_l  # Not needed because it is equivalent to "else"
    g_cond1 = 1
    g_cond2 = 1 / 2 * (1 - np.cos(np.divide(beta - k, s_l, out=np.zeros_like(k, dtype=np.float64), where=s_l!=0) / (1 - beta) * np.pi))
    g_cond3 = 0
    g_cond23 = np.where(cond2, g_cond2, g_cond3)
    g_l = np.where(cond1, g_cond1, g_cond23)
    return g_l

def _image_supression(image):
    y = image
    M, N = image.shape
    D0 = (np.arange(M), np.arange(N))  # Inline equation after -Equation (2)
    D1 = (np.arange(M-1), np.arange(N))  # Inline equation after -Equation (3)
    D2 = (np.arange(M-1), np.arange(N-1)) # Inline equation after -Equation (4)
    y1 = 1 / np.sqrt(2) * (y[1:, :] - y[:-1, :])  # -Equation (2)
    y2 = 1/ np.sqrt(2) * (y1[:, 1:] - y1[:, :-1])  # -Equation (3)
    # Using the Freedman-Diaconis rule to determine a suitable kmax
    data = image.ravel()
    q25, q75 = np.percentile(data, [25, 75])
    iqr = q75 - q25
    h = 2 * iqr / (len(data) ** (1/3))  # Optimal bin width
    # Find the max bin index kmax
    # This represents the last bin that has a count > 0
    kmax = int((np.max(data) - np.min(data)) // h)
    return y2, kmax

def _noise_variance_estimation(image):
    """Estimation of image noise variance. 
    --- Args -----------------------------------------------------------
        - image (ndarray): 2D image with some Gaussian noise
    --- Returns --------------------------------------------------------
        - sigma_w (float): Noise standard deviation of the image under Gaussian noise assumption.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by K. Rank et al., 1999
        https://doi.org/10.1049/ip-vis:19990238
        https://digital-library.theiet.org/doi/abs/10.1049/ip-vis%3A19990238 (DOI does not work for some reason)
    """
    supressed_image, kmax = _image_supression(image)  # Step 1
    hk, k, alpha_opt = _compute_histogram(supressed_image, kmax)  # Step 2
    sigma_w = _histogram_evaluation(hk, k, alpha_opt)  # Step 3
    return sigma_w

def _optimize_histogram(alpha, sigma, kmax):
    alphamax = (kmax+0.5)/np.max(sigma)
    if np.isinf(alphamax) or np.isnan(alphamax):
        alphamax = (kmax+0.5)/0.5
    boundaries = (0, alphamax)
    res = sp.optimize.minimize_scalar(_loss,bounds=boundaries,args=(sigma,kmax),method='bounded')
    alpha_opt = res.x
    return alpha_opt

def _histogram_evaluation(h_k, k, alpha, beta=2.15, l_max=4):
    k64 = k.astype(np.int64)
    s_l = np.sqrt(np.divide(np.sum(k64**2 * h_k), np.sum(h_k), out=np.zeros((1,), dtype=np.float64), where=np.sum(h_k) != 0))
    for _ in range(l_max):
        g_l = _cosine_fadeout_function(k64, s_l, beta)
        s_l = np.sqrt(np.divide(np.sum(k64**2 * g_l * h_k), np.sum(g_l * h_k), out=np.zeros((1,), dtype=np.float64), where=np.sum(g_l * h_k)!=0))
    sigma = np.divide(s_l, alpha, out=np.zeros((1,), dtype=np.float64), where=alpha!=0)
    return sigma

def _hk(alpha, sigma_flat, kmax):
    """Histogram function."""
    values = alpha * sigma_flat
    bins = np.floor(values + 0.5).astype(np.int64).ravel()
    counts = np.bincount(bins)
    # Strictly enforce the array length to be exactly kmax + 1
    if len(counts) > kmax:
        counts = counts[:kmax]  
    else:
        counts = np.pad(counts, (0, (kmax) - len(counts)))
    # Apply the factor of 2 for the k=0 case
    if len(counts) > 0:
        counts[0] *= 2
    return counts

def _hk_unoptimized(alpha, sigma, k_test, k_test1, k_test2):
    # First Condition for k == 0
    cond1 = 2 * ((0 <= alpha * sigma) & (alpha * sigma < 1/2))
    # Second Condition for k != 0
    cond2 = (k_test1 <= alpha * sigma) & (alpha * sigma < k_test2)
    # Apply the np.where function
    hist_cond = np.where(k_test == 0, cond1, cond2)
    h_k = np.sum(hist_cond, axis=0)
    return h_k

def _loss(alpha, sigma, kmax):
    """To optimize the histogram."""
    good_sample_range = np.array([100, 200])  # According to the author
    return np.square(np.min(_hk(alpha, sigma, kmax)) - np.mean(good_sample_range))

def _loss_unoptimized(alpha, sigma, k_test, k_test1, k_test2):
    good_sample_range = np.array([100, 200])  # According to the author
    return np.square(np.min(_hk_unoptimized(alpha, sigma, k_test, k_test1, k_test2)) - np.mean(good_sample_range))

# ======================================================================
# FRINGE PROFILOMETRY BASED ON AN ADAPTIVE VERSION OF THE
# DUAL-TREE COMPLEX WAVELET TRANSFORM BIAS (DTCWT) REMOVAL FRAMEWORK
# BY NG ET AL., 2012/2013
# ======================================================================

def dtcwt_fringe_analysis(I, f0_C, f1_max_C, f1_min_C, f_maj, stds, version=2012, GV=None):
    """DTCWT demodulation of fringe images.
    --- Args -----------------------------------------------------------
        - I (ndarray): Image stack of the form [Reference fringe image, object fringe images]
        - f0_C (tuple): Coordinates of the carrier frequency component in the spatial frequency domain (RTFTP).
        - f1_max_C: Outermost point of the elliptical band-pass filter at the angle of the carrier frequency component (RTFTP).
        - f1_min_C: Innermost point of the elliptical band-pass filter at the angle of the carrier frequency component (RTFTP).
        - f_maj: Major axis of the elliptical band-pass filter (RTFTP)
        - sigma: Standard deviation in x and y of the Gaussian blur on the elliptical band-pass filter to mitigate the Gibbs effect (RTFTP).
        - dtcwt_version=2012 (int): Year of the paper the DTCWT is based on (2012 or 2013)
        - GV=None (num): Expected fringeimage intensity value range. 1 for normalized images, 255 for uint8 images etc.
    --- Returns --------------------------------------------------------
        - riesz_transformed_fringe (dict): AC component of the DTCWT-demodulated fringe image
        - bias (ndarray): DC component of the DTCWT-demodulated fringe image
        - phase (ndarray): Wrapped fringe phase determined by the Riesz kernel-based structure tensor.
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
        Builds upon the original DTCWT bias removal by Ng et al., 2012/2013
        https://doi.org/10.1364/AO.51.005909
        https://doi.org/10.1109/ISCAS.2013.6571950
    """
    size_y, size_x = I.shape
    f0_norm = _normalize_frequency(f0_C, size_x, size_y)
    f1_max_norm = _normalize_frequency(f1_max_C, size_x, size_y)
    f1_min_norm = _normalize_frequency(f1_min_C, size_x, size_y)
    fs_norm = 1  # 1 sample per pixel
    # Subband levels that contain significant fringe energy
    # This would be the old version
    # dphi_dx_max, dphi_dx_min = _phase_gradient(unwrap_phase_init)  
    # l_min, l_max = _fringe_energy_subbands(f0_norm, fs_norm, f_maj, dphi_dx_min)
    # This is the new version
    l_min, l_max = _fringe_energy_subbands(f0_norm, fs_norm, f1_max_norm, f1_min_norm)
    # Noise variance Estimation
    sigma = _noise_variance_estimation(I)
    sigma_norm = sigma
    # Image enhancement
    stds_norm = _normalize_frequency(stds, size_x, size_y)
    bias_free_fringe, bias = _adaptive_bias_removal_denoising(I, l_min, l_max, sigma_norm, stds_norm, version, GV=GV)
    # Phase calculation and Phase Unwrapping
    # Phase Unwrapping of the first image
    riesz_transformed_fringe = _riesz_transform(bias_free_fringe)
    phase = _get_unwrappable_phase(riesz_transformed_fringe)
    if np.isnan(phase).any():
        # This string will show up in the VS Code error popup
        raise ValueError(f"NaN detected!")
    return riesz_transformed_fringe, bias, phase

def dtcwt_fpp(fringe_image, f0_C, f1_max_C, f1_min_C, f_maj, sigma, dtcwt_version, multiprocessing=False, unwrap_method="pritt", GV=None):
    """Wrapper function to call the adaptive DTCWT demodulation on image stacks.
    --- Details --------------------------------------------------------
        Performs a standard Fourier transform profilometry (FTP) demodulation (by M. Takeda et al., 1982/1983), which is automated using the Radon transform in the spatial frequency domain, called RTFTP.
        Then performs a bias estimation based on the dual-tree complex wavelet transform (DTCWT) for preservation of spatial resolution (by W. Ng et al., 2012/2013).
    --- Args -----------------------------------------------------------
        - fringe_image (ndarray): Image stack of the form [Reference fringe image, object fringe images]
        - f0_C (tuple): Coordinates of the carrier frequency component in the spatial frequency domain.
        - f1_max_C: Outermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f1_min_C: Innermost point of the elliptical band-pass filter at the angle of the carrier frequency component.
        - f_maj: Major axis of the elliptical band-pass filter
        - sigma: Standard deviation in x and y of the Gaussian blur on the elliptical band-pass filter to mitigate the Gibbs effect.
        - dtcwt_version=2012 (int): Year of the paper the DTCWT is based on (2012 or 2013)
        - multiprocessing=False (bool): Toggle CPU multiprocessing for acceleration
        - unwrap_method="pritt" (str): Unwrapping method, one of "lei", "herraez", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza <num iter>"
        - GV=None (num): Expected fringeimage intensity value range. 1 for normalized images, 255 for uint8 images etc.
    --- Returns --------------------------------------------------------
        - I_RTFTP (ndarray): AC component of the FTP-demodulated fringe image
        - I_DTCWT (ndarray): AC component of the DTCWT-demodulated fringe image
        - I_DC_RTFTP (ndarray): DC component of the FTP-demodulated fringe image
        - I_DC_DTCWT (ndarray): DC component of the DTCWT-demodulated fringe image
        - unwrap_diff_RTFTP (ndarray): Relative unwrapped phase of the FTP-demodulated fringe image
        - unwrap_diff_DTCWT (ndarray): Relative unwrapped phase of the DTCWT-demodulated fringe image
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    if multiprocessing:
        dtcwt_fringe_analysis_multiprocess = ray.remote(dtcwt_fringe_analysis)
        runs = len(fringe_image)
        future_to_idx = {}
        futures = []           
        results_dtcwt = [None] * runs
        for p in range(runs):
            f = dtcwt_fringe_analysis_multiprocess.remote(fringe_image[p],f0_C[p], f1_max_C[p], f1_min_C[p], f_maj[p], sigma[p], version=dtcwt_version, GV=GV)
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
                results_dtcwt[p] = results
        I_DTCWT, I_DC_DTCWT, phase_dtcwt = zip(*results_dtcwt)
        I_DTCWT = np.stack(I_DTCWT, axis=0)
        I_DC_DTCWT = np.stack(I_DC_DTCWT, axis=0)
        phase_dtcwt = np.stack(phase_dtcwt, axis=0)
    else:
        I_DTCWT = []
        I_DC_DTCWT = []
        phase_dtcwt = []
        t0_dtcwt = time.perf_counter()
        for p in range(len(fringe_image)):
            I, B, p = dtcwt_fringe_analysis(fringe_image[p], f0_C[p], f1_max_C[p], f1_min_C[p], f_maj[p], sigma[p], version=dtcwt_version, GV=GV)
            I_DTCWT.append(I)
            I_DC_DTCWT.append(B)
            phase_dtcwt.append(p)
        t1_dtcwt = time.perf_counter()
        print("Processing time RTFTP in s:", t1_dtcwt-t0_dtcwt)
        I_DTCWT = np.array(I_DTCWT)
        I_DC_DTCWT = np.array(I_DC_DTCWT)
        phase_dtcwt = np.array(phase_dtcwt)
    I_DTCWT = {k: [dic[k] for dic in I_DTCWT] for k in I_DTCWT[0]}
    unwrap_diff_DTCWT = relative_phase(phase_dtcwt, unwrap_method=unwrap_method)
    return I_DTCWT, I_DC_DTCWT, unwrap_diff_DTCWT
