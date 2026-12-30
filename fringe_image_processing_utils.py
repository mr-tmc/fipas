import cv2
import kamui
import numpy as np
import ray
import scipy as sp
import skimage
from algotom.prep.phase import (
    unwrap_phase_based_cosine_transform,
    unwrap_phase_based_fft,
    unwrap_phase_iterative_fft,
)


#==================== Phase Unwrapping ====================
def _fast_phase_unwrap(phase_map, method="lei"):
    """Wrapper function to perform many phase unwrapping algorithms in parallel.
    --- Args -----------------------------------------------------------
        - phase_map (ndarray): Wrapped phase image stack.
        - method="lei" (str): Defines the method to use. One of
            "lei", "herraez", "abdulrahman", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza <num of iters>"
    --- Returns --------------------------------------------------------
        unwrapped_phase (ndarray)
    --- Notes ----------------------------------------------------------
        Based on:
        Lei et al., 2015, https://doi.org/10.1016/j.ijleo.2015.04.070
        Herraez et al., 2002, https://doi.org/10.1364/AO.41.007437
        Abdul-Rahman et al., 2005, https://doi.org/10.1117/12.611415
        Costantini (kamui), 1998, https://doi.org/10.1109/36.673674
        Bioucas-Dias et al. (puma), 2007, https://doi.org/10.1109/TIP.2006.888351
        Ghiglia et al., 1994, https://doi.org/10.1364/JOSAA.11.000107
        Pritt et al., 1994, https://doi.org/10.1109/36.297989
        Marinez-Carranza et al., 2017, https://doi.org/10.1364/AO.56.007079
    """
    # Validate input shape
    if not isinstance(phase_map, np.ndarray) or len(phase_map.shape) != 3:
        raise ValueError("Input `phase_map` must be a 3D NumPy array.")
    # Distribute the work across multiple workers
    runs = len(phase_map)
    future_to_idx = {}
    futures = []           
    unwrapped_results = [None] * runs
    for p in range(runs):
        f = _unwrap_single_phase.remote(phase_map[p].copy(), method)
        futures.append(f)
        future_to_idx[f] = p
    resources = ray.cluster_resources()
    num_cpus = resources.get("CPU", 1)
    while futures:
        returns = min(num_cpus, len(futures))
        try:
            done, futures = ray.wait(futures, num_returns=returns)
            for f in done:
                results = ray.get(f)
                p = future_to_idx[f]
                unwrapped_results[p] = results
        except Exception:
            import traceback
            traceback.print_exc()
            print("id(features):", id(futures))
            print("len(futures):", len(futures))
            print("returns:", returns)
            print("types:", {type(x) for x in futures})
            print("unique refs:", len(set(futures)))
            raise
    # Combine results back into a NumPy array
    unwrapped_phase = np.stack(unwrapped_results, axis=0)
    print("Unwrapping done")
    return unwrapped_phase

def relative_phase(phase, unwrap_method="lei", correct=False):
    """Performs modulo 2pi phase subtraction and phase unwrapping.
    --- Args -----------------------------------------------------------
        - phase (ndarray): Wrapped phase image stack of the form [Reference phase, Object phase].
        - method="lei" (str): Defines the method to use. One of
            "lei", "herraez", "abdulrahman", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza <num of iters>"
        - correct=False (bool): Toggles slope and offset correction of the resulting phase maps (offset with respect to first pixel).
    --- Returns --------------------------------------------------------
        unwrapped_diff (ndarray): Unwrapped phase, relative to the first of the image stack.
    --- Notes ----------------------------------------------------------
        Based on:
        Lei et al., 2015, https://doi.org/10.1016/j.ijleo.2015.04.070
        Herraez et al., 2002, https://doi.org/10.1364/AO.41.007437
        Abdul-Rahman et al., 2005, https://doi.org/10.1117/12.611415
        Costantini (kamui), 1998, https://doi.org/10.1109/36.673674
        Bioucas-Dias et al. (puma), 2007, https://doi.org/10.1109/TIP.2006.888351
        Ghiglia et al., 1994, https://doi.org/10.1364/JOSAA.11.000107
        Pritt et al., 1994, https://doi.org/10.1109/36.297989
        Marinez-Carranza et al., 2017, https://doi.org/10.1364/AO.56.007079
    """
    method = unwrap_method.split(" ")[0]
    wrapped_phase_diff = np.angle(np.multiply(np.exp(1j*phase), np.exp(-1j*phase[0])))
    if method in ["lei", "herraez", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza"]:
        unwrap_phase = _fast_phase_unwrap(wrapped_phase_diff.astype(np.float32), method=unwrap_method)
    elif unwrap_method == "abdulrahman":
        unwrap_phase = skimage.restoration.unwrap_phase(wrapped_phase_diff.astype(np.float32), rng=42)
    if np.any(np.ravel([[(np.abs(unwrap_phase[-(i%2), -(j%2)]-unwrap_phase[-(j%2), -(i%2)])>2*np.pi) for i in range(4)] for j in range(4)])):
        correct = True
    if correct:
        unwrap_phase_slope_corr = remove_phase_slope(unwrap_phase, mask=None, corners=True)
        unwrap_diff = apply_absolute_offset(unwrap_phase_slope_corr)
    else:
        unwrap_diff = unwrap_phase
    return unwrap_diff

# Define a remote function for phase unwrapping
@ray.remote
def _unwrap_single_phase(slice_data, method="lei"):
    """Function to perform phase unwrapping.
    --- Args -----------------------------------------------------------
        - slice_data (ndarray): 2D wrapped phase image.
        - method="lei" (str): Defines the method to use. One of
            "lei", "herraez", "kamui", "puma", "ghiglia", "pritt", "martinezcarranza <num of iters>"
    --- Returns --------------------------------------------------------
        unwrapped_phase (ndarray)
    --- Notes ----------------------------------------------------------
        Based on:
        Lei et al., 2015, https://doi.org/10.1016/j.ijleo.2015.04.070
        Herraez et al., 2002, https://doi.org/10.1364/AO.41.007437
        Costantini (kamui), 1998, https://doi.org/10.1109/36.673674
        Bioucas-Dias et al. (puma), 2007, https://doi.org/10.1109/TIP.2006.888351
        Ghiglia et al., 1994, https://doi.org/10.1364/JOSAA.11.000107
        Pritt et al., 1994, https://doi.org/10.1109/36.297989
        Marinez-Carranza et al., 2017, https://doi.org/10.1364/AO.56.007079
        """ 
    method_split_list = method.split(" ")
    if len(method_split_list) > 1:
        method = method_split_list[0]
        iters = int(method_split_list[1])
    if method == "lei":
        cv2.setNumThreads(1)
        if not isinstance(slice_data.flatten()[0], np.float32):
            slice_data = np.ascontiguousarray(slice_data, dtype=np.float32)
        slice_data = np.nan_to_num(slice_data)
        unwrap_params = cv2.phase_unwrapping.HistogramPhaseUnwrapping.Params()
        image_shape = slice_data.shape
        unwrap_params.height = image_shape[0]
        unwrap_params.width = image_shape[1]
        phase_unwrapper = cv2.phase_unwrapping.HistogramPhaseUnwrapping.create(unwrap_params)
        unwrapped_phase = phase_unwrapper.unwrapPhaseMap(slice_data)
    elif method == "herraez":
        unwrapped_phase = skimage.restoration.unwrap_phase(slice_data, rng=42) 
    elif method == "kamui":
        unwrapped_phase = kamui.unwrap_dimensional(slice_data)
    elif method == "puma":
        unwrapped_phase = kamui.unwrap_dimensional(slice_data, method="gc")
    elif method == "ghiglia":
        unwrapped_phase = unwrap_phase_based_cosine_transform(slice_data)
    elif method == "pritt":
        unwrapped_phase = unwrap_phase_based_fft(slice_data)
    elif method == "martinezcarranza":
        unwrapped_phase = unwrap_phase_iterative_fft(slice_data, iters)
    return unwrapped_phase

def apply_absolute_offset(phase_diff_stack, bg_row=0, bg_col=0):
    """Slides every unwrapped 3D shape up or down so the specified background pixel rests at exactly 0.0.
    --- Args -----------------------------------------------------------
        - phase_diff_stack (np.ndarray): Unwrapped phase, relative to the first of the image stack.
        - bg_row (int): The row index of the known flat background pixel.
        - bg_col (int): The column index of the known flat background pixel.
    --- Returns --------------------------------------------------------
        absolute_phase_stack (ndarray): Unwraped phase with subtracted offset
    """
    # 1. Extract the offset value for EVERY image simultaneously.
    # This creates a 1D array of shape (N,) containing the height of the corner pixel.
    offsets = phase_diff_stack[:, bg_row, bg_col]
    # 2. Reshape the 1D array to (N, 1, 1) so NumPy knows how to broadcast it 
    # across the (N, rows, cols) image stack.
    offsets_3d = offsets[:, None, None]
    # 3. Subtract the offsets in one C-optimized step. No loops required.
    absolute_phase_stack = phase_diff_stack - offsets_3d
    return absolute_phase_stack

def remove_phase_slope(phase_stack, mask=None, corners=True):
    """Fits a unique 2D plane to EACH image in a 3D phase stack and subtracts that specific plane from its respective image.
    --- Args -----------------------------------------------------------
        - phase_stack (np.ndarray): 3D array of unwrapped phase (N_images, rows, cols).
        - mask=None (np.ndarray): 2D boolean array (rows, cols). True indicates 
            the flat background region to use for the fits.
        - corners=True (bool): If True uses the for corners of the image to fit the plane
    --- Returns --------------------------------------------------------
        corrected_stack (ndarray): Unwraped phase with subtracted plane
    """
    num_images, rows, cols = phase_stack.shape
    # Create coordinate grids
    Y, X = np.mgrid[0:rows, 0:cols]
    # Isolate data for the fit and format it for the batch solver
    if mask is not None:
        x_fit = X[mask]
        y_fit = Y[mask]
        # Extract masked pixels for all images. 
        # phase_stack[:, mask] gives (N_images, N_pixels). 
        # We transpose to (N_pixels, N_images) so each column is a target for lstsq.
        z_fit = phase_stack[:, mask].T 
    else:
        if corners:
            mask = np.zeros((rows, cols), dtype=np.bool_)
            # 3. Turn the 4 corners to True
            mask[0, 0] = True         # Top-Left
            mask[0, -1] = True         # Top-Right
            mask[-1:, 0] = True         # Bottom-Left
            mask[-1, -1] = True         # Bottom-Right
            x_fit = X[mask]
            y_fit = Y[mask]
            # Extract masked pixels for all images. 
            # phase_stack[:, mask] gives (N_images, N_pixels). 
            # We transpose to (N_pixels, N_images) so each column is a target for lstsq.
            z_fit = phase_stack[:, mask].T 
        else:
            x_fit = X.flatten()
            y_fit = Y.flatten()
            # Reshape the entire stack and transpose to (N_pixels, N_images)
            z_fit = phase_stack.reshape(num_images, -1).T
    # Set up the design matrix A (shape: N_pixels, 3)
    A = np.c_[x_fit, y_fit, np.ones_like(x_fit)]
    # Solve for the coefficients for ALL images simultaneously
    # coeffs will have shape (3, N_images)
    coeffs, _, _, _ = np.linalg.lstsq(A, z_fit, rcond=None)
    # Reshape the coefficients so they broadcast across the (N_images, rows, cols) grid
    a = coeffs[0, :].reshape(num_images, 1, 1)
    b = coeffs[1, :].reshape(num_images, 1, 1)
    c = coeffs[2, :].reshape(num_images, 1, 1)
    # Generate a unique fitted plane for every image simultaneously
    fitted_planes = a * X + b * Y  + c# (Not needed as constant phase offset is not the result of a wrongly shifted cariier frequency)
    # Subtract the planes from the stack
    corrected_stack = phase_stack - fitted_planes
    return corrected_stack

# ======================================================================
# RIESZ TRANSFORM AND PROFILOMETRY HELPER FUNCTIONS
# ======================================================================

def _riesz_transform(data, axes=(-2, -1)):
    """2D Riesz transform.
    --- Args -----------------------------------------------------------
        data (ndarray)
        axes (array-like): Specifies the two dimensions considered for the transform
    --- Returns --------------------------------------------------------
        - dict: 'original', 'riesz_x', 'riesz_y', 'amplitude', 'phase', 'orientation', 'complex_proxy', "riesz_x_kernel", "riesz_y_kernel" matching input shape.
    """
    data = data.astype(float)
    ndim = data.ndim
    # 1. Resolve axes indices (handle negative indices like -1)
    # This ensures we know exactly which numeric dimensions we are targeting.
    axes = tuple(a % ndim for a in axes)
    row_axis, col_axis = axes
    rows = data.shape[row_axis]
    cols = data.shape[col_axis]
    # 2. Transform to Frequency Domain
    # np.fft.fft2 automatically iterates over all non-specified axes (the stack).
    f_image = np.fft.fft2(data, axes=axes)
    # 3. Generate Frequency Grids (2D only)
    ky_vec = np.fft.fftfreq(rows)
    kx_vec = np.fft.fftfreq(cols)
    ky, kx = np.meshgrid(ky_vec, kx_vec, indexing='ij')
    # 4. Calculate Radius and Kernels (2D only)
    radius = np.sqrt(kx**2 + ky**2)
    radius[0, 0] = 1.0  # Avoid div/0
    riesz_x_kernel_2d = -1j * kx / radius
    riesz_y_kernel_2d = -1j * ky / radius
    # Force DC to 0
    riesz_x_kernel_2d[0, 0] = 0
    riesz_y_kernel_2d[0, 0] = 0
    # 5. Broadcast Kernels to match Input Shape
    # We need to reshape the 2D kernels so Numpy can broadcast them against the N-D data.
    # If data is (10, 256, 256) and axes=(-2,-1), kernel must become (1, 256, 256).
    # Start with a shape of all 1s
    kernel_shape = [1] * ndim
    # Set the spatial dimensions to the correct sizes
    kernel_shape[row_axis] = rows
    kernel_shape[col_axis] = cols
    # Reshape the kernels
    riesz_x_kernel = riesz_x_kernel_2d.reshape(kernel_shape)
    riesz_y_kernel = riesz_y_kernel_2d.reshape(kernel_shape)
    # 6. Apply Kernels (Broadcasting handles the stack automatically)
    f_riesz_x = f_image * riesz_x_kernel
    f_riesz_y = f_image * riesz_y_kernel
    # 7. Inverse FFT
    riesz_x = np.fft.ifft2(f_riesz_x, axes=axes).real
    riesz_y = np.fft.ifft2(f_riesz_y, axes=axes).real
    # --- Derived Properties ---
    riesz_mag = np.sqrt(riesz_x**2 + riesz_y**2)
    return {
        'original': data,
        'riesz_x': riesz_x,
        'riesz_y': riesz_y,
        'amplitude': np.sqrt(data**2 + riesz_mag**2),
        'phase': np.arctan2(riesz_mag, data),
        'orientation': np.arctan2(riesz_y, riesz_x),
        'complex_proxy': data + 1j * riesz_mag,
        "riesz_x_kernel": riesz_x_kernel,
        "riesz_y_kernel": riesz_y_kernel
    }

def _get_unwrappable_phase(riesz_results):
    """Uses the Riesz transform-based structure tensor to determine a phase map for a bias-free fringe image
    --- Args -----------------------------------------------------------
        riesz_results (dict): The result of a Riesz transform applied on a bias-free fringe image (see _riesz_transform)
    --- Returns --------------------------------------------------------
        wrapped_phase (ndarray)
    --- Notes ----------------------------------------------------------
        Based on the algorithm described by Ö. Atmaca et al., 2026
    """
    data = riesz_results['original']
    rx = riesz_results['riesz_x']
    ry = riesz_results['riesz_y']
    # 1. Center the data 
    # keepdims=True makes the result broadcastable (e.g., shape becomes (t, 1, 1))
    means = np.mean(data, axis=(-2, -1), keepdims=True)
    data_centered = data - means
    # 2. Structure Tensor to find dominant orientation
    # Using keepdims=True here means we don't need to manually reshape u_x and u_y later!
    Jxx = np.sum(rx**2, axis=(-2, -1), keepdims=True)
    Jyy = np.sum(ry**2, axis=(-2, -1), keepdims=True)
    Jxy = np.sum(rx * ry, axis=(-2, -1), keepdims=True)
    # 3. Double-angle formula
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    # 4. Calculate direction vectors (they automatically inherit the (t, 1, 1) shape)
    u_x = np.cos(theta)
    u_y = np.sin(theta)
    # 5. Project Riesz vector onto this dominant axis
    signed_imaginary = rx * u_x + ry * u_y
    # 6. Compute Phase
    return np.arctan2(signed_imaginary, data_centered)

# ======================================================================
# FRINGE IMAGE SIMULATION FUNCTIONS. THESE WERE TRANSLATED FROM MATLAB
# TO PYTHON FROM THE CODE BY BUDIANTO (PolyU Hong Kong) AND THEN
# SLIGHTLY ADJUSTED
# https://staff.eie.polyu.edu.hk/enpklun/inpainting-for-fringe-projection-profilometry-based-on-geometrically-guided-iterative-regularization/
# ======================================================================

def generate_ref_and_shape_fringe(Sz, f0x, f0y, type, artifact, seed=None, phi0=0):
    """Creates bias to be imposed on a fringe image.
    --- Args -----------------------------------------------------------
        - Sz (int): Desired image size in pixels
        - f0x, f0y (float): Spatial frequency components in cycles per pixel
        - type (str): One of "cona", "cone", and "peaks"
        - seed (int): Random seed to change artifacts (noise and specular patch)
        - phi0 (float): Phase shift
    --- Returns --------------------------------------------------------
        - refFringe (ndarray): Reference frine image
        - shape_fringe (ndarray): Fringe image with object and artifacts
        - shape_fringe_original (ndarray): Fringe image with object, without artifacts
        - shape (ndarray): Original phase map of the object
    --- Notes ----------------------------------------------------------
        Code by Budianto and Daniel Pak Kong Lun was translated from MATLAB to Python and slightly adjusted.
        Original code can be found here:
        https://staff.eie.polyu.edu.hk/enpklun/inpainting-for-fringe-projection-profilometry-based-on-geometrically-guided-iterative-regularization/ 
    """
    if seed is not None:
        np.random.seed(seed=seed)
    scale = 20 / Sz
    x = np.arange(-Sz + 1, Sz + 1)
    y = np.arange(-Sz + 1, Sz + 1)
    X, Y = np.meshgrid(x, y)
    # Base fringe amplitude (0 to 1)
    a = 1 / 2 
    b = 1 / 2
    ref_phase = 2 * np.pi * (f0x * X + f0y * Y) + phi0
    if type == 'cona':  # 3 / 4 of a cone
        shape = Sz - np.sqrt((X ** 2 + Y ** 2) * 2)
        shape = np.where(shape > 0, shape, 0) * scale
        shape[int(Sz):, int(Sz):] = 0 
    elif type == 'cone':
        shape = Sz - np.sqrt((X ** 2 + Y ** 2) * 2)
        shape = np.where(shape > 0, shape, 0) * scale
    elif type == 'peaks':
        shape = peaks(2 * Sz)[::-1]
    else:
        shape = np.zeros_like(X)
    input_phase = ref_phase + shape
    if f0x==0 and f0y==0:
        input_phase = np.zeros_like(input_phase)
    # 1. OPTICAL SIGNAL (Pure light arriving at the lens)
    shape_fringe = a + b * np.sin(input_phase)
    refFringe = a + b * np.sin(ref_phase)
    M, N = shape_fringe.shape
    shape_fringe_original = shape_fringe.copy()
    # 2. BIAS & AUTO-EXPOSURE
    if artifact['bias'] == 1:
        shape_fringe += get_bias(M, N)
        # The camera meters the scene and reduces exposure time to prevent the brightest spot from clipping.
        # This scales the maximum optical signal down to 1.0.
        exposure_factor = 1.0 / np.max(shape_fringe)
        shape_fringe = shape_fringe * exposure_factor
        # Optional: Apply the exact same exposure factor to the reference fringe?
        # In a real setup, camera exposure is usually locked between reference and object shots.
        # Uncomment the next line if you want the reference fringe to darken by the same amount.
        # refFringe = refFringe * exposure_factor
    # 3. SENSOR NOISE (Added after exposure calculation)
    # Real camera noise (shot noise/read noise) is added at the sensor level, independent of the incoming light scaling.
    if artifact['noise'] > 0.0:
        noise = np.random.normal(0, artifact["noise"], (M,N))
        shape_fringe += noise
        ref_noise = np.random.normal(0, artifact["noise"], (M,N))
        #refFringe += ref_noise
    # 4. SPECULAR GLARE / "THE HOLE"
    # This represents a reflection so bright (or an artificial data patch) that it defies the auto-exposure 
    # and forces maximum saturation (1.0).
    if artifact['distrType'] == 1 and artifact['distrSize'] >= 1:
        num = 1
        shape_fringe, nonzero, zeropos = get_distortion(shape_fringe, num, artifact['distrSize'])
    elif artifact['distrSize'] >= 1:
        num = round(M * N * artifact['distrPers'] / artifact['distrSize'] ** 2)
        shape_fringe, nonzero, zeropos = get_distortion(shape_fringe, num, artifact['distrSize'])
    # 5. FINAL SENSOR CLIPPING
    # The absolute limits of the physical sensor bit-depth (0 to 1). 
    # This will clip the noise and the specular patch, but the bias + fringes will fit nicely inside.
    shape_fringe = np.clip(shape_fringe, 0, 1)
    refFringe = np.clip(refFringe, 0, 1)
    return refFringe, shape_fringe, shape_fringe_original, shape

def get_bias(M, N, factor=0.05):
    """Creates bias to be imposed on a fringe image.
    --- Args -----------------------------------------------------------
        M, N (int): Size of the resulting bias
        factor (float): Multipilication factor to control bias emphasis
    --- Returns --------------------------------------------------------
        bias (ndarray)
    """
    bias = np.zeros((M, N))
    A, B, C, D, E, F = 200, 268, 525, 130, 395, 4500
    # NumPy slicing: array[start_row : end_row + 1, start_col : end_col + 1]
    bias[A:B+1, A:C+1] = 7.0 * factor
    bias[B:C+1, D:C+1] = 1.1 * factor
    bias[A:D+1, E:F+1] = 0.8 * factor
    bias[E:C+1, E:E+81] = 0.8 * factor
    bias[B+50:B+161, A:F+26] = 7.8 * factor
    bias = rotate_bias(bias, 20, M, N)
    return bias

def rotate_bias(inpbias, angle, M, N):
    """Rotates bias terms imposed on a fringe image.
    --- Args -----------------------------------------------------------
        inpbias (ndarray): Bias terms 
        angle (float): Rotation angle
        M, N (int): Size of the resulting bias
    --- Returns --------------------------------------------------------
        biasnew (ndarray): Rotated bias terms
    """
    biastmp = sp.ndimage.rotate(inpbias, angle, reshape=True)
    biasnew = biastmp[135:M + 135, 135:N + 135]
    return biasnew

def get_distortion(shape_fringe, nRand, sz):
    """Adds a square specular patch to a fringe image.
    --- Args -----------------------------------------------------------
        shape_fringe (ndarray): Fringe image 
        nRand (int): Random number for the placement of the specular patch
        sz (int): Size of the specular patch in pixels
    --- Returns --------------------------------------------------------
        fringe (ndarray): Fringe with specular patch
        nonzero (ndarray): Specular patch
        pos (list): Coordinates of the specular patch
    """
    fringe = shape_fringe.copy()
    nonzero = np.ones_like(shape_fringe)
    M, N = shape_fringe.shape
    if nRand < 5:
        row = np.random.randint(sz + 50, M - sz * 2 - 50, size=nRand)
        col = np.random.randint(sz + 50, N - sz * 2 - 50, size=nRand)
    else:
        row = np.random.randint(sz, M - sz * 2, size=nRand)
        col = np.random.randint(sz, N - sz * 2, size=nRand)
    for i in range(nRand):
        # Set to 1.0 to simulate an oversaturated specular highlight (glare).
        # Because auto-exposure is already applied, 1.0 perfectly hits the sensor's maximum limit.
        fringe[row[i] - sz // 2:row[i] + sz // 2, col[i] - sz // 2:col[i] + sz // 2] = 1.0
        nonzero[row[i] - sz // 2:row[i] + sz // 2, col[i] - sz // 2:col[i] + sz // 2] = 0
    pos = [row[-1] - sz // 2 + 1, col[-1] - sz // 2 + 1, row[-1] + sz // 2, col[-1] + sz // 2]
    return fringe, nonzero, pos

def peaks(n):
    """Peaks function known from MATLAB.
    --- Args -----------------------------------------------------------
        n (int): Size in pixels
    --- Returns --------------------------------------------------------
        Z (ndarray): Height profile of the peaks function
    """
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    Z = 3 * (1 - X) ** 2 * np.exp(-(X ** 2) - (Y + 1) ** 2) - 10 * (X / 5 - X ** 3 - Y ** 5) * np.exp(-X ** 2 - Y ** 2) - 1 / 3 * np.exp(-(X + 1) ** 2 - Y ** 2)
    return Z
