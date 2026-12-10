# CIFAR-10 corruption matching: selection and held-out evaluation

Prepared December 10, 2026 · Matching runs completed December 8, 2026 (America/Denver) · 1,000 selection originals + 1,000 evaluation originals

## Executive summary

This experiment asks whether an image-similarity method can recover the **exact clean original** of a corrupted CIFAR-10 image from 1,000 candidates. On held-out evaluation images, SSIM had the highest overall accuracy: **98.19% top-1 and 98.59% top-5**. LPIPS and SSCD each achieved about **97.05–97.07% top-5**. These are retrieval results, not class-prediction accuracies. [1](evidence/evaluation/evaluation_overall_top1_top5.csv)

The Fourier choices were determined using selection images and then frozen. Global **R = 0.1** achieved **88.61% top-1**, compared with **88.27%** for full-spectrum Fourier. Using a separately frozen cutoff for each corruption/severity condition achieved **88.82%**. These are small descriptive differences; no statistical significance is claimed.

Overall selection and evaluation accuracies differed by less than **0.54 percentage points** for every reported method/policy and both top-k measures. However, performance varied sharply by corruption: at contrast severity 5, SSCD achieved **100% top-1**, while SSIM achieved **1.9%**. A strong overall average does not imply robustness under every condition. [2](evidence/evaluation/selection_vs_evaluation_overall.csv) [3](evidence/evaluation/evaluation_condition_top1_top5.csv)

## 1. Experimental setup

This study replaces the earlier diffusion timestep axis with **corruption type and severity**. It uses clean CIFAR-10 images and their corrupted versions; it does not generate images from diffusion-model checkpoints or train new models.

| Setting | Value |
|---|---|
| Dataset | Selected images from the CIFAR-10 **training** split |
| Selection group | 1,000 originals, 100 from each of ten classes |
| Evaluation group | 1,000 different originals, 100 per class |
| Separation | Groups disjoint; IDs from the earlier 100-image study excluded |
| Corruption input | Native 32×32 RGB pixels |
| Conditions | 15 corruption types × five severity settings = 75 |
| Corruption repetitions | One generated realization per image/condition; not the earlier five-repetition noise-bank design |
| Corrupted queries | 75,000 per group; **150,000 total** |
| Gallery | The 1,000 clean originals from the query's own group |
| Correct match | The exact source image ID, not simply the same class |
| Measures | LPIPS, SSIM, SSCD, MSE, PSNR, and Fourier distances |
| Outcomes | Top-1 and top-5 exact-original retrieval accuracy, with fractional tie credit |

The grouping, preprocessing, frozen protocol and runtime are recorded in the [evaluation configuration](evidence/evaluation/run_config.json). The [pilot manifest](evidence/pilot/pilot_manifest.json) records corruption seeds, parameters and generator provenance.

The corruption procedure adapts the CIFAR-specific reference implementation used for CIFAR-10-C, including its severity settings, with modern-library compatibility changes and explicit per-image seeds. **This is a custom retrieval experiment on CIFAR-10 training images, not a result on the official released CIFAR-10-C test benchmark.** Exact equivalence to the original benchmark's pixels is not established.

| Family | Corruptions |
|---|---|
| Noise | Gaussian noise, shot noise, impulse noise |
| Blur | Defocus blur, glass blur, motion blur, zoom blur |
| Weather-style effects | Snow, frost, fog |
| Other appearance/digital changes | Brightness, contrast, elastic transform, pixelation, JPEG compression |

Every condition starts from the clean original. Severity 2 is not obtained by corrupting severity 1 again. Severity numbers represent type-specific parameter settings, not equal distortion amounts across types. Exact settings are in [severity_parameters.json](evidence/pilot/severity_parameters.json).

## 2. Actual corruption examples

The following are **selection-pilot examples**, produced before full matching: ten originals, one per class, with Clean → Severity 1 → … → Severity 5. They demonstrate the transformations; they are not evaluation retrieval successes or failures. The same source image appears across each row. Display pixels are enlarged four times with nearest-neighbor interpolation; the source resolution remains 32×32. [4](evidence/pilot/selected_images.json)

### Contrast: visible structure becomes less distinct

![Selection-pilot contrast examples: ten clean originals and five corruption severities](figures/pilot_contrast.png)

The columns show decreasing contrast. This illustration gives context for the severe-contrast results later in the report, but the pictured selection originals are different from the evaluation images used for those numbers.

<details>
<summary>Gaussian-noise examples</summary>

![Selection-pilot Gaussian noise examples](figures/pilot_gaussian_noise.png)

Each column is an independently seeded corruption of the clean image at its specified severity. It is not a continuous diffusion trajectory.

</details>

<details>
<summary>Fog examples</summary>

![Selection-pilot fog examples](figures/pilot_fog.png)

These examples illustrate weather-style appearance changes, not retrieved candidate lists.

</details>

## 3. What top-1, top-5 and the metrics mean

For each query, a method assigns a score to all 1,000 clean candidates. **Top-1** asks whether the exact original is ranked first. **Top-5** asks whether it is among the first five. Another cat image is incorrect when the true source is a particular cat image. Uniform random retrieval has expected accuracy **0.1% top-1** and **0.5% top-5** with this gallery size.

Ties receive fractional credit. For example, two candidates tied for first give the correct original 1/2 credit. If three candidates are ahead and four candidates tie for the remaining two top-five places, the correct original in that tie group receives 2/4 credit. The same tolerance-based grouping is used in selection and evaluation. Details are preserved in the [frozen protocol](evidence/evaluation/frozen_protocol.json).

| Method | Representation and comparison | Better match |
|---|---|---|
| MSE | Mean squared RGB pixel difference on 64×64 images, scaled to [0,1] | Lower |
| PSNR | −10 log10(MSE), peak value 1; ranking uses underlying MSE | Higher; identical ranking to MSE |
| SSIM | RGB structural similarity; Gaussian window 11, sigma 1.5, population covariance, data range 1 | Higher |
| LPIPS | Pretrained AlexNet with calibrated LPIPS v0.1; 64×64 RGB in [−1,1] | Lower |
| SSCD | Pretrained copy-detection embedding; 320×320 RGB, ImageNet normalization; cosine similarity of normalized embeddings | Higher |
| Fourier | 64×64 grayscale log-power FFT features; RMS feature difference within the retained frequency region | Lower |

Native corrupted images are resized with bilinear interpolation **after corruption**. MSE, PSNR, SSIM, LPIPS and Fourier use 64×64 inputs; SSCD uses 320×320 inputs. Upsampling adds no source information. The representations and input sizes differ, so method differences cannot be attributed solely to frequency versus perceptual information. Raw metric scores have different units; the report compares retrieval accuracy instead. [5](evidence/evaluation/run_config.json)

For Fourier, RGB values in [−1,1] are converted to grayscale using weights (0.299, 0.587, 0.114), spatially mean-centered, then transformed with an orthonormal 2D FFT. Features are `log1p(abs(FFT)**2)`. Phase is discarded and the DC bin is excluded. A cutoff R includes the cumulative frequency disk **0 < r ≤ R**, where **r = sqrt(fx² + fy²)** in cycles per prepared-image pixel. R is a frequency radius, not a correlation coefficient. FFT does not automatically remove noise.

## 4. Held-out matching results

| Method / policy | Evaluation top-1 | Evaluation top-5 |
|---|---|---|
| SSIM | 98.19% | 98.59% |
| LPIPS (AlexNet) | 95.13% | 97.07% |
| SSCD (cosine) | 94.54% | 97.05% |
| Fourier: frozen per-condition cutoffs | 88.82% | 89.95% |
| Fourier: frozen global R = 0.1 | 88.61% | 89.84% |
| Fourier: full spectrum | 88.27% | 89.65% |
| MSE / PSNR | 87.28% | 90.63% |

![Evaluation top-1 and top-5 accuracy by method and frozen Fourier policy](figures/evaluation_overall.png)

**How to read this figure:** bars show the percentage of queries that recover their exact original in the first position or first five positions. Each value averages 75 equally sized corruption/severity conditions. MSE and PSNR are combined visually because their rankings and accuracies are identical. Source: [overall evaluation CSV](evidence/evaluation/evaluation_overall_top1_top5.csv).

SSIM leads both overall measures in this sample. LPIPS and SSCD have very similar top-5 results; their difference is only about **0.023 percentage points**, so the ordering alone should not be treated as a meaningful performance separation. Top-5 is a more permissive retrieval criterion, not a separate image-processing improvement.

## 5. Fourier choices were frozen before evaluation

The candidate cutoffs were **0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, and full spectrum**. Selection top-1 accuracy was averaged over the 75 conditions to choose a global cutoff. A separate top-1 winner was also recorded for each condition. Exact ties in selection accuracy were resolved by choosing the smallest radius, with full spectrum last. No cutoff was optimized for top-5 or using evaluation outcomes. [6](evidence/selection/selection_cutoff_choices.json)

Global R = 0.1 was selected with **88.71% selection top-1**, and achieved **88.61% evaluation top-1**. On evaluation, it exceeded full-spectrum Fourier by **0.333 percentage points** at top-1. The frozen per-condition policy exceeded the global policy by **0.213 percentage points** at top-1 and **0.116 percentage points** at top-5.

These modest differences support using the selected policies for this tested setup, but do not identify a universal optimal radius. **60 of 75 selection conditions had multiple equally best candidate cutoffs.** A reported radius can therefore be a deterministic tie choice rather than a uniquely supported optimum. The condition-specific policy also assumes the corruption type and severity are known.

<details>
<summary>All frozen per-condition R values (selected on selection images only)</summary>

| Corruption | Severity 1 | Severity 2 | Severity 3 | Severity 4 | Severity 5 |
|---|---|---|---|---|---|
| Gaussian noise | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| Shot noise | 0.025 | 0.05 | 0.05 | 0.05 | 0.05 |
| Impulse noise | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| Defocus blur | 0.025 | 0.025 | 0.025 | 0.025 | 0.05 |
| Glass blur | 0.05 | 0.05 | 0.05 | 0.1 | 0.05 |
| Motion blur | 0.05 | 0.05 | 0.075 | 0.05 | 0.075 |
| Zoom blur | 0.075 | 0.075 | 0.05 | 0.075 | 0.075 |
| Snow | 0.05 | 0.075 | 0.125 | 0.2 | 0.2 |
| Frost | 0.05 | 0.1 | 0.125 | 0.15 | 0.25 |
| Fog | 0.15 | 0.125 | 0.05 | 0.05 | 0.05 |
| Brightness | 0.05 | 0.05 | 0.1 | 0.15 | 0.15 |
| Contrast | 0.125 | 0.125 | 0.05 | 0.025 | 0.025 |
| Elastic transform | 0.075 | 0.075 | 0.075 | 0.075 | 0.075 |
| Pixelate | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| Jpeg compression | 0.025 | 0.025 | 0.05 | 0.025 | 0.025 |

These values are copied from the original [selection choices](evidence/selection/selection_cutoff_choices.json), which also list all tied best methods. They were not re-estimated on evaluation images. Frequency units are cycles per prepared 64×64-image pixel.

</details>

## 6. Selection versus evaluation

| Method / policy | Selection top-1 | Evaluation top-1 | Change (pp) |
|---|---|---|---|
| SSIM | 98.27% | 98.19% | -0.085 |
| LPIPS (AlexNet) | 95.00% | 95.13% | +0.127 |
| SSCD (cosine) | 94.60% | 94.54% | -0.063 |
| Fourier: frozen per-condition cutoffs | 88.90% | 88.82% | -0.080 |
| Fourier: frozen global R = 0.1 | 88.71% | 88.61% | -0.101 |
| Fourier: full spectrum | 88.42% | 88.27% | -0.145 |
| MSE / PSNR | 87.81% | 87.28% | -0.531 |

![Differences in overall top-1 and top-5 accuracy between evaluation and selection](figures/selection_evaluation_difference.png)

**How to read this figure:** zero means equal group accuracy; points to the left mean lower evaluation accuracy. Differences are **percentage points**, not relative percent changes. The display uses a narrow, explicitly labeled difference scale to make the small changes visible. Full top-1/top-5 values are in the [comparison CSV](evidence/evaluation/selection_vs_evaluation_overall.csv).

All overall changes were under 0.54 percentage points in magnitude. This is evidence of similar aggregate performance on the two sampled image groups under the fixed setup. It does not imply that each condition was equally stable: for example, full-spectrum Fourier at fog severity 2 decreased by **5.9 percentage points**. The groups contain different originals and different galleries, so these are descriptive group comparisons, not paired per-image effects. [7](evidence/evaluation/selection_vs_evaluation_conditions.csv)

## 7. Results differ by corruption type

![Top-1 matching accuracy by corruption type, averaged across five severities](figures/evaluation_corruption_top1.png)

![Top-5 matching accuracy by corruption type, averaged across five severities](figures/evaluation_corruption_top5.png)

**How to read these heatmaps:** each row is a corruption type, each column a metric or frozen policy, and each cell is mean accuracy across its five severities. Brighter cells indicate higher accuracy. Both figures use the same 0–100% scale. Labels are rounded to one decimal; exact values are available in the [corruption summary](evidence/evaluation/evaluation_by_corruption_top1_top5.csv). Averaging can hide a failure at a particular severity.

The following conditions illustrate why it is useful to inspect details rather than choose a method solely from the overall average. They are selected descriptive examples, not an exhaustive list or a significance test. [3](evidence/evaluation/evaluation_condition_top1_top5.csv)

| Condition | Method | Top-1 | Top-5 |
|---|---|---|---|
| Contrast, severity 5 | SSIM | 1.9% | 7.0% |
| Contrast, severity 5 | LPIPS (AlexNet) | 14.5% | 41.1% |
| Contrast, severity 5 | SSCD (cosine) | 100.0% | 100.0% |
| Contrast, severity 5 | Fourier: frozen global R = 0.1 | 0.1% | 0.5% |
| Fog, severity 5 | SSIM | 94.8% | 98.5% |
| Fog, severity 5 | LPIPS (AlexNet) | 91.0% | 98.7% |
| Fog, severity 5 | SSCD (cosine) | 89.3% | 95.7% |
| Fog, severity 5 | Fourier: frozen global R = 0.1 | 0.2% | 1.0% |
| Elastic transform, severity 1 | SSIM | 89.4% | 93.4% |
| Elastic transform, severity 1 | LPIPS (AlexNet) | 99.9% | 100.0% |
| Elastic transform, severity 1 | SSCD (cosine) | 100.0% | 100.0% |
| Elastic transform, severity 1 | Fourier: frozen global R = 0.1 | 81.9% | 91.2% |

At contrast severity 5, SSCD retains high matching accuracy while the frozen global Fourier policy reaches the uniform-random expectations of 0.1% top-1 and 0.5% top-5. This observation does not establish the underlying mechanism. Fog severity 5 is also difficult for this Fourier representation. Elastic transform severity 1 illustrates a different case where LPIPS and SSCD outperform SSIM. No single method dominates every corruption condition.

## 8. Accuracy across severity settings

![Evaluation top-1 and top-5 matching accuracy versus corruption severity](figures/evaluation_severity.png)

**How to read this figure:** each point averages 15 corruption types at the indicated severity setting. Connecting lines help follow the settings; they do not represent a diffusion trajectory or repeated corruption of the same output. The scale is 0–100%, and each point represents 15,000 queries that reuse the same 1,000 originals. Source: [severity summary](evidence/evaluation/evaluation_by_severity_top1_top5.csv).

Severity is not calibrated to the same distortion magnitude across corruption types. Individual methods or types need not change monotonically, particularly when random corruption realizations or multiple reference parameters differ between severity settings. Refer to the condition CSV when explaining a particular curve segment.

## 9. Verification and limits of the evidence

The preparation and pilot stages preceded matching. The earlier server logs reported 450 passing corruption test cases, and full generation reported 150,000 saved/verified PNGs with all 750 pilot outputs matching exactly. The full-generation manifest itself is not copied into this report package; its hash is recorded in the matching configurations. The original pilot artifacts and the metric-validation report are included.

| Stage | Evidence and scope |
|---|---|
| Corruption pilot | 750 images from ten selection originals; copied panels match recorded artifact hashes |
| Metric validation | Identity, symmetry, repeat/batch consistency, MSE/PSNR reference and rank equivalence, SSIM constants, Fourier direct formula/Parseval and phase behavior, fractional ties; smoke test used 300 selection queries and ten candidates |
| Full selection | 75,000 queries; evaluation unopened; full scores and frozen choices saved |
| Selection top-5 | Saved scores reused; original top-1 verified; no choices changed |
| Full evaluation | 75,000 queries; 1,200 score blocks; same metric code/runtime and frozen choices; no new cutoffs selected |
| Report verification | Uploaded summary hashes verified; condition aggregates and selection/evaluation differences reconciled; unchanged choices confirmed |

Sources: [metric validation](evidence/metric_validation/validation_report.json), [selection manifest](evidence/selection/selection_manifest.json), [selection top-5 manifest](evidence/selection_top5/top5_manifest.json), and [evaluation manifest](evidence/evaluation/evaluation_manifest.json). The evaluation startup probes reported maximum LPIPS absolute discrepancy of approximately **5.44 × 10⁻⁸** from the reference calculation; the other listed discrepancies were at most **4.52 × 10⁻¹³**. These are numerical implementation checks, not uncertainty estimates for accuracy. [8](evidence/evaluation/backend_checks.json)

Important interpretation limits:

- **Repeated originals:** 75,000 queries come from 1,000 originals per group, so the queries are not independent image observations. No confidence intervals or significance tests are reported.
- **Fixed sample and corruption realization:** results concern the sampled CIFAR-10 originals and one realization per condition. They do not establish performance across all possible noise seeds or datasets.
- **Different preprocessing:** SSCD uses a larger input and a different representation; Fourier discards color and phase. This is a comparison of implemented pipelines, not a controlled isolation of one feature property.
- **Known-condition policy:** per-condition Fourier cutoffs require the corruption type and severity to be known.
- **Custom benchmark:** corruptions were applied to selected training images. This is not official CIFAR-10-C classification accuracy and is not an ImageNet-C experiment.
- **No memorization claim:** retrieving a known clean original from a corrupted image does not establish diffusion-model memorization or generalization.
- **Review scope:** this local report checks exported summaries and recorded validations. Full per-query score matrices remain on the server and were not independently reranked during report assembly. Evaluation retrieval galleries are not pictured here; the image panels are explicitly labeled selection-pilot demonstrations.

## 10. What this experiment establishes and what can follow

We completed the selection/evaluation comparison of six similarity-method families under 75 corruption conditions, measured top-1 and top-5 exact-original retrieval, and tested frozen Fourier choices on separate originals. SSIM had the highest aggregate accuracy, while corruption-specific results showed substantial exceptions. Frozen Fourier cutoffs yielded small improvements over full-spectrum Fourier in the held-out group.

Useful follow-up work would be to inspect actual top-five retrieved candidates for severe contrast and fog, then test whether those patterns persist across additional corruption seeds. If uncertainty estimates are added, they should account for repeated observations of the same original rather than treating all queries independently. An ImageNet/ImageNet-C extension would require a separate baseline and comparable retrieval design; it has not been run here.

## Reproducibility and source files

| Component | Recorded value |
|---|---|
| Pillow | 11.3.0 |
| lpips | 0.1.4 |
| numpy | 1.26.4 |
| scikit-image | 0.25.2 |
| scipy | 1.15.3 |
| torch | 2.9.1 |
| torchvision | 0.24.1 |
| GPU | NVIDIA L40S |
| CUDA runtime | 12.8 |
| Feature / pair / query batch | 8 / 32 / 64 |

The GPU server stores the completed evaluation in `/yunity/poil08/cifar10_evaluation_matching_001`. Its score blocks contain full scores and per-query displayed top-five candidate IDs. Displayed candidate lists use stable exact-score ordering; fractional top-k credit can differ from a single displayed list when tolerance ties cross the boundary.

- [Evaluation overall results](evidence/evaluation/evaluation_overall_top1_top5.csv)
- [Evaluation condition results](evidence/evaluation/evaluation_condition_top1_top5.csv)
- [Selection/evaluation comparisons](evidence/evaluation/selection_vs_evaluation_conditions.csv)
- [Frozen cutoff choices](evidence/evaluation/selection_cutoff_choices.json)
- [Evaluation configuration](evidence/evaluation/run_config.json) and [completion manifest](evidence/evaluation/evaluation_manifest.json)
- [Selection top-5 results](evidence/selection_top5/overall_top1_top5.csv)
- [Pilot manifest](evidence/pilot/pilot_manifest.json), [pilot image records](evidence/pilot/pilot_images.csv), and [corruption parameter settings](evidence/pilot/severity_parameters.json)
- [Figure-generation script](reproduce_figures.py): run `python reproduce_figures.py` from this report folder with NumPy and Matplotlib installed to recreate the five statistical figures from packaged CSVs.

Evidence files are unmodified copies. Paths inside original manifests refer to complete server or pilot archives, which are not all duplicated in this small report package. All embedded Markdown images and report evidence links are relative to this report folder.
