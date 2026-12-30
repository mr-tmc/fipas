import os
import time

import numpy as np
import ray  # For multiprocessing of image stacks
from fipa_plots import *
from fringe_image_processing_dtcwt import dtcwt_fpp
from fringe_image_processing_fipas import (
    digitial_four_step_phase_shifting,
    phi_3_phase_shift,
)
from fringe_image_processing_rtftp import rtftp
from fringe_image_processing_utils import *
from fringe_image_processing_utils import _get_unwrappable_phase, _riesz_transform

# ---------- Needed for repeated use ----------
ray.shutdown()
np.seterr(invalid='raise', divide='raise')

# ======================================================================
# Fringe image processing/demodulation framework
# ======================================================================

def fringe_image_processing(fringe_image, dtcwt_version=2012, multiprocessing=False, average_image_processing=False, correct=True, unwrap_method="pritt", GV=None):
    """Singe fringe image demodulation framework.
    --- Details --------------------------------------------------------
        Performs a standard Fourier transform profilometry (FTP) demodulation (by M. Takeda et al., 1982/1983), which is automated using the Radon transform in the spatial frequency domain, called RTFTP.
        Then performs a bias estimation based on the dual-tree complex wavelet transform (DTCWT) for preservation of spatial resolution (by W. Ng et al., 2012/2013).
    --- Args -----------------------------------------------------------
        - fringe_image (ndarray): Image stack of the form [Reference fringe image, object fringe images]
        - dtcwt_version=2012 (int): Year of the paper the DTCWT is based on (2012 or 2013)
        - multiprocessing=False (bool): Toggle CPU multiprocessing for acceleration
        - average_image_processing=False (bool): Toggles whether to perform the FTP with one bandpass filter based on an average or to perform it on each image individually 
        - correct=True (bool): Toggle slope and offset correction of the resulting phase images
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
    I_RTFTP, I_DC_RTFTP, unwrap_diff_RTFTP, f1_max_C, f1_min_C, f0_C, f_maj, sigma = rtftp(fringe_image, multiprocessing=multiprocessing, average_image_processing=average_image_processing, correct=correct, unwrap_method=unwrap_method)
    I_DTCWT, I_DC_DTCWT, unwrap_diff_DTCWT = dtcwt_fpp(fringe_image, f0_C, f1_max_C, f1_min_C, f_maj, sigma, dtcwt_version, multiprocessing=multiprocessing, unwrap_method=unwrap_method, GV=GV)
    ray.shutdown()
    return I_RTFTP, I_DTCWT, I_DC_RTFTP, I_DC_DTCWT, unwrap_diff_RTFTP, unwrap_diff_DTCWT

# ======================================================================
# Helper functions
# ======================================================================

def sign_correction(unwrap_diff, shape):
    """Flips the sign of an unwrapped relative phase to minimize the error against its ground truth.
    --- Args -----------------------------------------------------------
        - unwrap_diff (ndarray): Unwrapped relative phase map.
        - shape (ndarray): True phase map of the object.
    --- Returns --------------------------------------------------------
        - unwrap_diff (ndarray): Phase map with correct sign.
    """
    rmse_pos = np.round(np.sqrt(np.mean((unwrap_diff[-1]-shape)**2)))
    rmse_neg = np.round(np.sqrt(np.mean((-unwrap_diff[-1]-shape)**2)))
    if rmse_neg < rmse_pos:
        unwrap_phase = -unwrap_diff[-1]
    else:
        unwrap_phase = unwrap_diff[-1]
    return unwrap_phase

def force_odd_dimensions(image):
    """Ensures an image has odd dimensions.
    --- Details --------------------------------------------------------
        By cropping the last row/column if dimensions are even.
    --- Args -----------------------------------------------------------
        - image (ndarray): 3D image stack.
    --- Returns --------------------------------------------------------
        - image (ndarray): Image with odd number of row and column pixels
    """
    _, rows, cols = image.shape
    # Check if rows are even
    if rows % 2 == 0:
        image = image[...,:-1,:]
    # Check if columns are even
    if cols % 2 == 0:
        image = image[...,:-1]
    return image

# ======================================================================
# Actual script
# ======================================================================

if __name__ == "__main__":
    y = input("Multiprocessing (Y/n))?")
    if y == "n": 
        multiprocessing = 0
    else:
        multiprocessing = 1
    if multiprocessing:
        max_allowed_cores = 2  # os.cpu_count() also possible.
        print(max_allowed_cores)
        ray.init(num_cpus=max_allowed_cores, ignore_reinit_error=True)
    # Lists to store multiple images in them
    Is = []  # Fringe images
    # Phase maps relative to a fringe image of a flat object
    unwrap_diffs_3psp = []  # 3-phase-shifted profilometry
    unwrap_diffs_rtftp = []
    unwrap_diffs_dtcwt = []
    unwrap_diffs_2srtp = []  # 2-shot Riesz transform profilometry
    unwrap_diffs_tounsi = []  # Digital four-step phase-shifted profilometry
    shapes = []
    # Image size in pixels
    NSample = 512
    # Fringe frequency in cycles per pixel for all images (comment out if cone and ppeaks should contain different frequencies)
    # fx, fy = 0.015, 0.015
    objOptions = ["cone", "peaks"]
    unwrap_method = "puma"
    with open("./rmse_values.txt", "w") as f:
        for objOption in objOptions:
            # Define simulated fringe images and their artifacts
            # Noises: Standard deviation of Gaussian noise
            # Biases: Binary value to toggle presence of bias
            # distrTypes: Binary value to toggle presence of specular patch
            # distrSizes: Size of the specular patch
            # distrPerss: Binary value to toggle presence of bias
            # seeds: Random seed for Gaussian noise and positions of specular patch
            if objOption == "cone":
                fx, fy = -0.01, 0.05
                noises = [0, 0.05, 0.1, 0.2]
                biases = [0, 1, 1, 1]
                distrTypes = [0, 1, 1, 1]
                distrSizes = [0, 20, 20, 20]
                distrPerss = [0, 1, 1, 1]
                seeds = [50 + i for i in range(4)]
            elif objOption == "peaks":
                fx, fy = 0.04, 0.02
                noises = [0, 0, 0, 0.3]
                biases = [0, 0, 1, 0]
                distrTypes = [0, 1, 0, 0]
                distrSizes = [0, 100, 0, 0]
                distrPerss = [0, 1, 0, 0]
                seeds = [18 + i for i in range(4)]
            for k in range(len(noises)):
                artifact = {}
                artifact["noise"] = noises[k]
                artifact["bias"] = biases[k]
                artifact["distrType"] = distrTypes[k]
                artifact["distrSize"] = distrSizes[k]
                artifact["distrPers"] = distrPerss[k]
                seed = seeds[k]
                # Generate simulated fringe images with phase shifts
                Iref0, Irec0, _, shape = generate_ref_and_shape_fringe(NSample, fx, fy, objOption, artifact, seed=seed)
                Iref2pi3, Irec2pi3, _, shape = generate_ref_and_shape_fringe(NSample, fx, fy, objOption, artifact, seed=seed, phi0=2*np.pi/3)
                Iref4pi3, Irec4pi3, _, shape = generate_ref_and_shape_fringe(NSample, fx, fy, objOption, artifact, seed=seed, phi0=4*np.pi/3)
                Iref0f0, Irec0f0, _, shape = generate_ref_and_shape_fringe(NSample, 0, 0, objOption, artifact, seed=seed, phi0=0)
                # Sort the images into stack arrays of the form [Reference fringe, Object fringe] for RTFTP and DTCWT
                I0 = np.stack([Iref0, Irec0])
                I2pi3 = np.stack([Iref2pi3, Irec2pi3])
                I4pi3 = np.stack([Iref4pi3, Irec4pi3])
                I0f0 = np.stack([Iref0f0, Irec0f0])
                Is.append(I0)
                # Determine wrapped phases with different algorithms
                print("Started processing")
                # Phase-shifted profilometry with three phase shifts
                t0_3phase = time.perf_counter()
                wrapped_3psp = phi_3_phase_shift(np.array([I0, I2pi3, I4pi3]))
                t1_3phase = time.perf_counter()
                # 2-shot Riesz transform profilometry (with spiral phase function)
                t0_rtp2 = time.perf_counter()
                R = _riesz_transform(I0 - I0f0)  # Apply spiral phase function to the two-shot fringe images
                wrapped_2srtp = _get_unwrappable_phase(R)
                t1_rtp2 = time.perf_counter()
                # Digital four-step phase shifted profiometry by Tounsi et al.
                t0_tounsi = time.perf_counter() 
                D = digitial_four_step_phase_shifting(I0)
                wrapped_tounsi = D["wrapped_phase"]
                t1_tounsi = time.perf_counter()
                # Determine unwrapped phases with RTFTP and DTCWT and unwrap other wrapped phase maps
                unwrap_diff_3psp = relative_phase(wrapped_3psp, unwrap_method=unwrap_method)
                I_RTFTP, I_DTCWT, I_DC_RTFTP, I_DC_DTCWT, unwrap_diff_RTFTP, unwrap_diff_DTCWT = fringe_image_processing(I0, dtcwt_version=2013, multiprocessing=multiprocessing, average_image_processing=False, unwrap_method=unwrap_method, GV=1, correct=True)
                unwrap_diff_2srtp = relative_phase(wrapped_2srtp, unwrap_method=unwrap_method)
                unwrap_diff_tounsi = relative_phase(wrapped_tounsi, unwrap_method=unwrap_method)
                # Sign correction of the relative phase ambiguity
                unwrap_phase_m1 = sign_correction(unwrap_diff_3psp, shape)
                unwrap_phase_m2 = sign_correction(unwrap_diff_RTFTP, shape)
                unwrap_phase_m3 = sign_correction(unwrap_diff_DTCWT, shape)
                unwrap_phase_m4 = sign_correction(unwrap_diff_2srtp, shape)
                unwrap_phase_m5 = sign_correction(unwrap_diff_tounsi, shape)
                unwrap_diffs_3psp.append(unwrap_phase_m1)
                unwrap_diffs_rtftp.append(unwrap_phase_m2)
                unwrap_diffs_dtcwt.append(unwrap_phase_m3)
                unwrap_diffs_2srtp.append(unwrap_phase_m4)
                unwrap_diffs_tounsi.append(unwrap_phase_m5)
                shapes.append(shape)
                # Plot results
                print("Processing time 3Phase in s:", t1_3phase-t0_3phase)
                print("Processing time 2SRTP in s:", t1_rtp2-t0_rtp2)
                print("Processing time D4-PS in s:", t1_tounsi-t0_tounsi)
                # Plot the fringe images acquired by the D4PS
                #plot_fringe_image(D['I_0'][-1])
                #plot_fringe_image(D['I_pi_2'][-1])
                #plot_fringe_image(D['I_pi'][-1])
                #plot_fringe_image(D['I_3pi_2'][-1])
                # Plot the Riesz transform components
                #frequency_domain_plot(np.fft.fftshift(np.squeeze(R["riesz_x_kernel"][0])).imag)
                #frequency_domain_plot(np.fft.fftshift(np.squeeze(R["riesz_y_kernel"][0])).imag)
                #frequency_domain_plot(np.angle(-np.fft.fftshift(np.squeeze(R["riesz_x_kernel"][0])+1j*np.squeeze(R["riesz_y_kernel"][0]))))
                dynamic_range = np.max(shape) - np.min(shape)
                print(dynamic_range)
                # Determine the RSME values from the ground truth (shape)
                f.write(objOption + ": " + 
                        f"noise:  {artifact["noise"]}, bias: {artifact["bias"]}, artifact on/off: {artifact["distrType"]}, specular patch size: {artifact["distrSize"]}, specular patch on/off: {artifact["distrPers"]}, "
                        f"3PSP: {np.round(np.sqrt(np.mean((unwrap_phase_m1-shape)**2))/dynamic_range*100, 4)}, " +
                        f"RTFTP: {np.round(np.sqrt(np.mean((unwrap_phase_m2-shape)**2))/dynamic_range*100, 4)}, " +
                        f"DTCWT: {np.round(np.sqrt(np.mean((unwrap_phase_m3-shape)**2))/dynamic_range*100, 4)}, " +
                        f"2SRTP: {np.round(np.sqrt(np.mean((unwrap_phase_m4-shape)**2))/dynamic_range*100, 4)}, " +
                        f"D4PS: {np.round(np.sqrt(np.mean((unwrap_phase_m5-shape)**2))/dynamic_range*100, 4)}\n")
    # Plot phase differences of the different algorithms with respect to the ground truth.
    plot_fipa_comparisons(Is, 
                            unwrap_diffs_3psp,
                            unwrap_diffs_rtftp, 
                            unwrap_diffs_dtcwt,
                            unwrap_diffs_2srtp,
                            unwrap_diffs_tounsi,
                            shapes)
