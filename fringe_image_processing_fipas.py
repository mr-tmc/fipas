import numpy as np

from fringe_image_processing_utils import _riesz_transform

# ======================================================================
# DIGITAL FOUR-STEP PHASE SHIFTING ALGORITHM (AND HELPER FUNCTIONS FOR CONVENIENCE) 
# ======================================================================

def auto_select_phase_shift(f0, components, magnitude):
    """Automatically selects the best Riesz component to use for the sign function
    --- Details --------------------------------------------------------
        By maximizing orientation equality with the original fringe pattern (f0).
    --- Args -----------------------------------------------------------
        - f0 (ndarray): Fringe image 
        - components (tuple): nth order Riesz transform components
        - magnitude (ndarray): nth order Riesz transform composite magnitudes
    --- Returns --------------------------------------------------------
        - best_component_idx (int)
    --- Notes ----------------------------------------------------------
        Problem described by Tounsi et al.
        https://doi.org/10.3389/aot.2026.1808901
        https://doi.org/10.1364/ASSL.2023.JW2A.16
        This solution is conceptualized by Ömer Atmaca
    """
    # Get reference orientation from the original image
    ref_ux, ref_uy = _get_riesz_orientation_field(f0)
    best_score = -np.inf
    best_candidate = None
    best_component_idx = -1
    # Test each possible component for the sign function
    for i, comp in enumerate(components):
        # Enforce non-zero sign (+1 or -1)
        sgn = np.sign(comp)
        sgn[sgn == 0] = 1
        # Generate the candidate phase-shifted image
        candidate_image = sgn * magnitude
        # Get candidate orientation and score it against the reference
        cand_ux, cand_uy = _get_riesz_orientation_field(candidate_image)
        score = _score_candidate_match(ref_ux, ref_uy, cand_ux, cand_uy)
        # Keep the candidate that preserves the structure best
        if score > best_score:
            best_score = score
            best_candidate = candidate_image
            best_component_idx = i
    return best_component_idx

def _get_riesz_orientation_field(image, axes=(-2, -1)):
    """Helper function: Computes the double-angle orientation vector field of an image
        using the Riesz transform instead of raw spatial gradients.
    --- Args -----------------------------------------------------------
        - image (ndarray): Fringe image composed with nth order Riesz transform 
        - axes=(-2, -1) (tuple): Defines the image dimensions 
    --- Returns --------------------------------------------------------
        - u_x / norm, u_y / norm (ndarray): Double-angle orientation vector field of the original fringe image
    --- Notes ----------------------------------------------------------
        Problem described by Tounsi et al.
        https://doi.org/10.3389/aot.2026.1808901
        https://doi.org/10.1364/ASSL.2023.JW2A.16
        This solution is conceptualized by Ömer Atmaca
    """
    # 1. Get the Riesz derivatives
    r_results = _riesz_transform(image, axes=axes)
    rx = r_results['riesz_x']
    ry = r_results['riesz_y']
    # 2. Compute LOCAL Structure Tensor components (NO np.sum here!)
    # We want a tensor for every single pixel.
    jxx = rx ** 2
    jyy = ry ** 2
    jxy = rx * ry
    # 3. Double-angle vectors
    u_x = jxx - jyy
    u_y = 2 * jxy
    # 4. Normalize to create unit vectors
    norm = np.sqrt(u_x**2 + u_y**2) + 1e-8
    return u_x / norm, u_y / norm

def _score_candidate_match(ref_ux, ref_uy, cand_ux, cand_uy):
    """Helper function: Scores the orientation match using the mean dot product of the vector fields.
    --- Details --------------------------------------------------------
        A score of 1.0 means perfect alignment; -1.0 means perfectly orthogonal.
    --- Args -----------------------------------------------------------
        - ref_ux, ref_uy (ndarray): Double-angle orientation vector field of the original fringe image 
        - cand_ux, cand_uy (tuple): Double-angle orientation vector field of a candidate fringe image 
    --- Returns --------------------------------------------------------
        - score (float): Mean score of the dot product between the original and the candidate fringe image
    --- Notes ----------------------------------------------------------
        Problem described by Tounsi et al.
        https://doi.org/10.3389/aot.2026.1808901
        https://doi.org/10.1364/ASSL.2023.JW2A.16
        This solution is conceptualized by Ömer Atmaca
    """
    dot_product = (ref_ux * cand_ux) + (ref_uy * cand_uy)
    return np.mean(dot_product)

def digitial_four_step_phase_shifting(data, axes=(-2, -1)):
    """Implements the Digital four-step phase-shifting technique using Riesz transforms
        as described by Tounsi et al.
    --- Details --------------------------------------------------------
        In simple terms: Hilbert transform causes a pi/2 phase shift. This takes the idea to 2 dimensions.
    --- Args -----------------------------------------------------------
        - data (ndarray): Fringe image stack
        - axes=(-2, -1) (tuple): Defines the image dimensions 
    --- Returns --------------------------------------------------------
        - dict: Contains the four phase-shifted fringe patterns and the final wrapped phase.
            'I_0', 'I_pi_2', 'I_pi', 'I_3pi_2', 'wrapped_phase'
    --- Notes ----------------------------------------------------------
        Based on Tounsi et al.
        https://doi.org/10.3389/aot.2026.1808901
        https://doi.org/10.1364/ASSL.2023.JW2A.16
    """
    # Base pattern (0 phase shift)
    f0 = data
    # --- 1st Order Riesz Transform (Eq. 3) ---
    r1 = _riesz_transform(f0, axes=axes)
    f1 = r1['riesz_x']
    f2 = r1['riesz_y']
    # --- 2nd Order Riesz Transform (Eq. 4) ---
    # f3 = r_x * (r_x * f) 
    r2_from_f1 = _riesz_transform(f1, axes=axes)
    f3 = r2_from_f1['riesz_x']
    f4 = r2_from_f1['riesz_y']
    # f5 = r_y * (r_y * f) 
    r2_from_f2 = _riesz_transform(f2, axes=axes)
    f5 = r2_from_f2['riesz_y']
    # --- 3rd Order Riesz Transform (Eq. 5) ---
    # f6 = r_x * r_x * (r_x * f) -> Riesz X of f3
    r3_from_f3 = _riesz_transform(f3, axes=axes)
    f6 = r3_from_f3['riesz_x']
    f7 = r3_from_f3['riesz_y']
    # f9 = r_y * r_y * (r_y * f) -> Riesz Y of f5
    r3_from_f5 = _riesz_transform(f5, axes=axes)
    f8 = r3_from_f5['riesz_x']
    f9 = r3_from_f5['riesz_y']
    # --- Generate Phase-Shifted Patterns (Eq. 6a - 6c) ---
    I_pi_2_mag = np.sqrt(f1**2 + f2**2)
    I_pi_mag = (f3 + f5)
    I_3pi_2_mag = np.sqrt(f6**2 + f9**2)
    # --- Signum Functions for Phase Correction ---
    fi_R1 = (f1, f2)
    #fi_R2 = (f3, f4, f5)
    fi_R3 = (f6, f7, f8, f9)
    sgn_u = np.sign(fi_R1[auto_select_phase_shift(f0, fi_R1, I_pi_2_mag)])
    #sgn_v = np.sign(f3)#fi_R2[auto_select_phase_shift(f0, fi_R2, I_pi_mag)]
    sgn_w = np.sign(fi_R3[auto_select_phase_shift(f0, fi_R3, I_3pi_2_mag)])
    sgn_u[sgn_u == 0] = 1
    #sgn_v[sgn_v == 0] = 1
    sgn_w[sgn_w == 0] = 1
    I_0 = f0 - np.mean(f0, axis=(-2, -1), keepdims=True)
    I_pi_2 = sgn_u * I_pi_2_mag
    I_pi = I_pi_mag  # sgn_v * I_pi_mag
    I_3pi_2 = sgn_w * I_3pi_2_mag
    # --- Calculate Modulo 2pi Phase (Eq. 8) ---
    # Using arctan2 instead of arctan safely resolves the full [-pi, pi] phase map
    numerator = I_3pi_2 - I_pi_2
    denominator = I_0 - I_pi
    wrapped_phase = np.arctan2(numerator, denominator)
    return {
        'I_0': I_0,
        'I_pi_2': I_pi_2,
        'I_pi': I_pi,
        'I_3pi_2': I_3pi_2,
        'wrapped_phase': wrapped_phase
    }

# ======================================================================
# 3-PHASE-SHIFTED PROFILOMETRY ALGORITHM
# ======================================================================

def phi_3_phase_shift(I):
    """Compute the wrapped phase from three intensity images.
    --- Args -----------------------------------------------------------
        I (ndarray): Image stack consisting of 3 phase-shifted fringe images
    --- Returns --------------------------------------------------------
        wrapped_phase (ndarray)
    """
    numerator = np.sqrt(3) * (I[0] - I[2])
    denominator = (2 * I[1]) - I[0] - I[2]
    wrapped_phase = np.arctan2(numerator, denominator)
    return wrapped_phase