# fipas

**A collection of fringe image processing algorithms (FIPAs), mainly for single fringe image demodulation.**

This repository contains scripts associated with the Image Processing Forum 2026 proceeding “Comparative analysis of integral transform-based single- and few-shot fringe image processing algorithms”.

---
## Features

The functions here contain mainly
- Simulations of fringe images with artifacts such as specular reflections, Gaussian noise, and bias in terms of rectangular shapes,
- Different fringe image demodulation algorithms such as
	- adaptive Radon transform-based Fourier transform profilometry (RTFTP),
	- adaptive bias removal based on dual-tree complex wavelet transform (DTCWT), which depends on the output of the RTFTP,
	- 2-shot Riesz transform profilometry,
	- common 3-step phase-shifted profilometry,
	- digital four-step phase-shifted profilometry,
- Plots for comparison of the abovementioned algorithms,

---
## Disclosures

The algorithms were developed at the Institute of Applied Optics (ITO) at the University of Stuttgart, Germany.  

### Contributor roles
The main contributors to the code are Ömer Atmaca, Mina Ebrahimnejad, and Wala Hasnaoui under the supervision of Prof. Dr. Alois Herkommer.


Certain aspects of the code of the original algorithm were simplified after initial development and, in the process, enhanced in robustness using large language models (Gemini and ChatGPT).

---
## Contributing

Bug reports, questions and ideas are welcome. Please [open an issue](https://github.com/mr-tmc/fipas/issues) before you start on a larger change. Contributions are released under the same MIT License as the rest of the project.

---
## Citation

If you find our work useful in your research, please cite:

```bibtex
@InProceedings{Atmaca_FBV.2026,
  author    = {Atmaca, \"Omer and Hasnaoui, Wala and Ebrahimnejad, Mina and Herkommer, Alois},
  booktitle = {Forum Bildverarbeitung 2026 = Image Processing Forum 2026},
  title     = {Comparative analysis of integral transform-based single- and few-shot fringe image processing algorithms},
  year      = {2026},
  editor    = {{L\"angle, Thomas} and {Heizmann, Michael}},
  doi      = {10.5445/KSP/1000196989},
  pages     = {35--46},
  publisher = {KIT Scientific Publishing},
  series    = {Forum Bildverarbeitung},
}
```

---
## Known issues

The `dtcwt` package requires `numpy<2`, while the newest versions of the rest of the packages might require `numpy>=2`. The `dtcwt` package is mandatory however, which forces an older version of the `kamui` phase unwrapping package with a known bug (which is resolved in newer versions of kamui but they mandate the newer numpy version): PUMA phase unwrapping with the `“gc”` option causes an error. This can be resolved by deleting line 89 in the init file of the installed `kamui` package, where it says `weights=weights,`.
Or just pick another phase unwrapping algorithm but the results will differ.

---
## To-Dos

- [ ] Fix package conflicts
- [ ] Improve comments
- [ ] Improve docstrings
- [ ] Add more algorithms
- [ ] Enhance algorithms
- [ ] Implement acceleration (JIT compilation, GPU processing, …)
- [ ] Restructure code
- [ ] …