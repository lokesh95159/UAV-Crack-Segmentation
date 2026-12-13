# DSU-S16 comparison audit

Reference: Yu, Y., Zhang, Y., Yu, J., & Yue, J. (2024). Lightweight decoder U-net crack segmentation network based on depthwise separable convolution. Multimedia Systems30,295. https://doi.org/10.1007/s00530-024-01509-3

Inspected evidence: publisher abstract; public architecture images Fig.1 (overall model),2 (DCM),4 (separable decoder),5 (neighbor fusion),6 (channel excitation),7 (refinement). Accessed21 November2026. The full subscription text and official source code were not obtained. No access control was bypassed and no authors were contacted.

Public diagram root: https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00530-024-01509-3/MediaObjects/
Files:530_2024_1509_Fig1_HTML.png,530_2024_1509_Fig2_HTML.png,530_2024_1509_Fig4_HTML.png,530_2024_1509_Fig5_HTML.png,530_2024_1509_Fig6_HTML.png,530_2024_1509_Fig7_HTML.png. These copyrighted source diagrams are not reproduced in the manuscript or delivered package.

Implemented design correspondence:
- Five encoder levels and four pooling stages; dense encoders; separable decoding.
- Bottleneck CBAM and cSE branches, concatenation/fusion, CBAM residual, dilation convolution.
- Three intermediate neighbor skips and shallow cSE skip.
- Nested residual convolution refinement before output.

Explicit independent choices (not verified original-paper settings): channels16/32/64/128/256; all specified3x3 kernels; DCM dilation2; cSE ratio16;7x7 CBAM spatial gate; BN in DSU-S16; binary head; exact concatenation and channel projection choices; common training loss, source sampling, learning rate and update budget. NIF direction is implemented by pooling the preceding high-resolution encoder feature. Inspect models.py for complete executable definitions.

Status: a trainable, comparable DSU-style baseline under the shared data/optimizer protocol. NOT a verified exact reproduction of published DSU-Net. Consequently, comparisons can support statements about the implemented DSU-S16 model, not superiority over the original Yu et al. results. Exact reproduction remains dependent on fuller original specifications or official code.
