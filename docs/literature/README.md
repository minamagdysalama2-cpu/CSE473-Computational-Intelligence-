# Team T01 — Literature & Method References

This document tracks the peer-reviewed papers, datasets, and software libraries cited across Milestone 1 (and will be extended for Milestone 2).

---

## Milestone 1 References

### 1. Dataset & Benchmark
1. **Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C., & Fei-Fei, L. (2015).**  
   *ImageNet Large Scale Visual Recognition Challenge (ILSVRC-2012).*  
   International Journal of Computer Vision (IJCV), 115(3), 211–252. https://arxiv.org/abs/1409.0575  
   *Used for:* Team T01's 10 assigned WordNet classes (`configs/shared/classes.json`), training pool (capped at 1,300/class), and official ILSVRC-2012 validation images (`50`/class) forming the project `TEST` split.

### 2. Variational Autoencoders, $\beta$-VAE & KL Annealing
2. **Kingma, D. P., & Welling, M. (2014).**  
   *Auto-Encoding Variational Bayes.*  
   International Conference on Learning Representations (ICLR 2014). https://arxiv.org/abs/1312.6114  
   *Used for:* Core `ConvVAE` encoder-decoder formulation, Gaussian latent prior $p(z) = \mathcal{N}(0, I)$, reparameterization trick $z = \mu + \sigma \odot \epsilon$, and ELBO objective.
3. **Higgins, I., Matthey, L., Pal, A., Burgess, C., Glorot, X., Botvinick, M., Mohamed, S., & Lerchner, A. (2017).**  
   *$\beta$-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.*  
   International Conference on Learning Representations (ICLR 2017). https://openreview.net/forum?id=Sy2fzU9gl  
   *Used for:* Controlled $\beta \in \{0.5, 1.0, 4.0\}$ trade-off study between reconstruction fidelity and KL regularization / latent disentanglement.
4. **Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A. M., Jozefowicz, R., & Bengio, S. (2016).**  
   *Generating Sentences from a Continuous Space.*  
   CoNLL 2016. https://arxiv.org/abs/1511.06349  
   *Used for:* Linear KL cost annealing (10-epoch warm-up vs. `warmup=0` ablation) to mitigate early posterior collapse.
5. **Burda, Y., Grosse, R., & Salakhutdinov, R. (2016).**  
   *Importance Weighted Autoencoders.*  
   ICLR 2016. https://arxiv.org/abs/1509.00519  
   *Used for:* Active latent unit activity threshold diagnostic ($\mathrm{Var}_{x \sim \mathrm{VAL}}(\mu_j(x)) > 0.01$).
6. **Odena, A., Dumoulin, V., & Olah, C. (2016).**  
   *Deconvolution and Checkerboard Artifacts.*  
   Distill. https://distill.pub/2016/deconv-checkerboard/  
   *Used for:* Choosing nearest-neighbor `Upsample(scale_factor=2)` + `3×3 Conv2d` instead of transposed convolutions in `ConvVAEDecoder`.

### 3. Latent Space Visualization
7. **van der Maaten, L., & Hinton, G. (2008).**  
   *Visualizing Data using t-SNE.*  
   Journal of Machine Learning Research (JMLR), 9(86), 2579–2605.  
   *Used for:* 2D non-linear projection of 128-d `VAL` posterior means $\mu$ (`m1_vae_latent_projection.png`).

### 4. Classification, Optimization & Reference Backbone
8. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).**  
   *Deep Residual Learning for Image Recognition.*  
   IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2016). https://arxiv.org/abs/1512.03385  
   *Used for:* Residual refinement blocks inside `ConvVAE` and the ImageNet-1k pretrained `ResNet-18` optimistic upper reference (`pretrained_resnet18`, evaluated on `224×224`, compared on `TEST` only).
9. **Loshchilov, I., & Hutter, F. (2019).**  
   *Decoupled Weight Decay Regularization (AdamW).*  
   ICLR 2019. https://arxiv.org/abs/1711.05101  
   *Used for:* `AdamW` optimization and cosine learning-rate scheduling across VAE and Milestone 1 classification experiments.
10. **Elfwing, S., Uchibe, E., & Doya, K. (2018).**  
    *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning (SiLU / Swish).*  
    Neural Networks, 107, 3–11. https://arxiv.org/abs/1702.03118  
    *Used for:* Smooth `SiLU` activations inside `ConvVAEEncoder` and `ConvVAEDecoder`.

### 5. Software & Tooling
11. **Paszke, A., Gross, S., Massa, F., et al. (2019).**  
    *PyTorch: An Imperative Style, High-Performance Deep Learning Library.*  
    NeurIPS 2019. https://pytorch.org/
12. **Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011).**  
    *Scikit-learn: Machine Learning in Python.*  
    JMLR, 12, 2825–2830. https://scikit-learn.org/
