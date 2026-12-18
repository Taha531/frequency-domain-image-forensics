# Method Comparison Summary

Total images: 140,002

## Method family ranking (by best individual feature AUC)

| Method family | Best feature | Best AUC | # features tested |
|---|---|---|---|
| radial_fft_spectrum | radial_fft_spectrum__radial_fft_falloff_slope | 0.661 | 13 |
| lbp_texture | lbp_texture__lbp_bin12 | 0.411 | 19 |
| noise_residual | noise_residual__noise_residual_std | 0.584 | 3 |
| whole_image_dct | whole_image_dct__wdct_ch0_ac_ratio | 0.431 | 9 |
| rgb_histogram_stats | rgb_histogram_stats__rgbhist_r_kurtosis | 0.450 | 12 |
| block_dct_8x8 | block_dct_8x8__block_dct_var_energy | 0.465 | 3 |

## Top 15 individual features overall

| Feature | Method family | AUC |
|---|---|---|
| radial_fft_spectrum__radial_fft_falloff_slope | radial_fft_spectrum | 0.661 |
| radial_fft_spectrum__radial_fft_bin11 | radial_fft_spectrum | 0.618 |
| radial_fft_spectrum__radial_fft_bin10 | radial_fft_spectrum | 0.615 |
| radial_fft_spectrum__radial_fft_bin9 | radial_fft_spectrum | 0.612 |
| radial_fft_spectrum__radial_fft_bin8 | radial_fft_spectrum | 0.602 |
| radial_fft_spectrum__radial_fft_bin6 | radial_fft_spectrum | 0.602 |
| radial_fft_spectrum__radial_fft_bin7 | radial_fft_spectrum | 0.600 |
| radial_fft_spectrum__radial_fft_bin5 | radial_fft_spectrum | 0.598 |
| lbp_texture__lbp_bin12 | lbp_texture | 0.411 |
| noise_residual__noise_residual_std | noise_residual | 0.584 |
| noise_residual__noise_residual_energy | noise_residual | 0.584 |
| lbp_texture__lbp_bin17 | lbp_texture | 0.581 |
| radial_fft_spectrum__radial_fft_bin4 | radial_fft_spectrum | 0.580 |
| lbp_texture__lbp_bin11 | lbp_texture | 0.424 |
| lbp_texture__lbp_bin0 | lbp_texture | 0.576 |

## Recommendation

Best-performing method family: **radial_fft_spectrum** (best AUC 0.661). See docs/STATS.md for interpretation and next steps before committing to this method for the modeling stage.
