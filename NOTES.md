## PROJECT NOTES

### Recent Notes
- CSI is correlated both in the frequency domain (between RBs) but also over power levels (CQI in first hand). => This makes models that can share representations of CSI over RBs and power levels more attractive. This was one of the advantages of the transformer architecture suggested in the CaFTRA paper. 


### Current Paper - Conditions
- 5G conditions - Uses BS and UE geolocation to predict CSI for RB. Finds correlations between CSI in frequency domain.
- Input: $\{BS_{geo}, UE_{geo}\}$
- Output: $CSI = \{RI, (CQI_1, CQI_2), (PMI_{i11}, PMI_{i13})\}$
- RB have the same power level : $P_{RB} = \frac{P_{tot}}{100} = constant$, since there are 100 RB per BS. 
- Since power level is constant across RBs, it is not a variable included in the model input.
- Input  shape: $(m, n) : (3550, 18)$ -- 5 BS x 3 coords + 1 UE x 3 coords as features
- Output shape: $(m, n) : (3550, 32500)$ -- 5 BS x 100 RB (CSI) x 65 OHE CSI values as fetures
- *Coords (x,y,z), 3550 UE, thus that many rows.


### Future Paper - Conditions
- 5000 UE with 4500/500 train-test split:
- Training: (4500 UE) X BS x 100 RB x 10 P_lvl x 65 OHE CSI values
- Training: (500 UE) X BS x 100 RB x 100 P_lvl x 65 OHE CSI values
- Input: $\{BS_{geo}, UE_{geo}, RB_{i}, P_{lvl}\}$
- Output: $CSI = \{RI, (CQI_1, CQI_2), (PMI_{i11}, PMI_{i13})\}$
- Problem: The training data only contains 10 discrete power levels (10, 20, ..., 100). What happens when testing data contains power level 15, 48 or some other intermediate value. Can the model interpolate and make good CSI prediction for intermediate power levels. 

### Ideas:
- Use diffusion model for data synthesis - order data with discrete data levels - then synthesize intermediate power level data with diffusion model and use the extended dataset for training the transformer model
- Set-up a model that generalizes well on the discrete power levels, no data synthesis. The model should be able to interpolate predictions... power level scales linearly... does that have a linear relationship on the Modulation and Code scheme (CQI). *Power level affects primarily CQI. 
- Split up the study into a pre-study (experimental) and a main study (CSI quality oriented). In the pre-study I explore different model architectures (VAE?, Transformer?, Diffusion?, GAN?). Only train on a subset of the data for faster training. 
- Big bottleneck is the training time - last model took 3 days for only one BS worth of data. How to make it more computationally efficient? Binary Encoding instead of One-Hot Encoding? From 65 features per CSI to 18 features ( = log2(4)^ + log2(16) + log2(16) + log2(24)^ + log2(5)^). What is the reason for using One-Hot Encoding for the CSI values? Sparse Matrix multiplications - Avoid exploding values, unstable variance? Could binary encoding be worth exploring with? Why not just normal non encoded values RI [1,4], CQI_1 [1,16], CQI_2 [1,16], PMI_i11 [1,24], PMI_i13 [1,5]

### Q. To Qian
- Binary encoding for CSI?
- Plan and Propose which models I want to experiment with and why. What could work well for data synthesis vs. what would work well for low variance (good generalization and can interpolate the power level relationship with CSI (CQI)). 


Techniques to test:
- Baseline: Transformer Encoder
- Baseline + MixUp
- Baseline + VAE Encoder (use for Encoding input to coninuous space and concat to input)
- Baseline + Contrastive Representation Learning (InfoNCE)
- Baseline + Diffusion model for data synthesis
