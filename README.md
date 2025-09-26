# Multivariate Time Series Anomaly Detection with Idempotent Reconstruction
Official repository for the paper "Multivariate Time Series Anomaly Detection with Idempotent Reconstruction".

# Introduction of this work
Reconstruction-based methods are competitive choices for multivariate time series anomaly detection (MTS AD). However, one challenge these methods may suffer is over generalization, where abnormal inputs are also well reconstructed. In addition, balancing robustness and sensitivity is also important for final performance, as robustness ensures accurate detection in potentially noisy data, while sensitivity enables early detection of subtle anomalies. To address these problems, inspired by idempotent generative network, we take the view from manifold and propose a novel module named **I**dempotent **G**eneration for **A**nomaly **D**etection (IGAD) which can be flexibly combined with a reconstruction-based method. We modify the manifold to make sure that normal time points can be mapped onto it while tightening it to drop out abnormal time points simultaneously. Regarding the latest findings of AD metrics, we evaluate IGAD on various methods with four real-world datasets, and they achieve visible improvements in VUS-PR than their predecessors, demonstrating the effective potential of IGAD for further improvements in MTS AD tasks.

![Architecture](pic/Architecture.svg)

# Step 1: Download the Repository
You should download this project and put it under the root path of your work space, like this:
```
The Root Path of Your Work Space/
  ├── Datasets/
  │   ├── TSB-AD-M
  ├── evaluation/
  ├── models/
  ...
  └── main.py/
```

# Step 2: Prepara Data
Our project follows the work pipeline proposed by the latest study "The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark" in NeurIPS 2024 D&B Track. Due to the limit of file size, please refer to their [official repository](https://github.com/TheDatumOrg/TSB-AD) to download the data with correct citations and licenses, then put them under the folder 'Datasets/TSB-AD-M'.

# Step 3: Train and Test
You can train a model enhanced by IGAD through a command like:
```
  python main.py --dataset {Dataset Name} --AD_Name {Model Name} --IGN --device {Specific Device}
```
Here, you can choose a dataset from: **(SMD, MSL, PSM, and SMAP)**, and select a model from **(FITS, ModernTCN, PerimidFormer, SARAD, TimesNet, OFA, AnomalyTransformer, FGANomaly, CAE_M, MTAD_GAT, OmniAnomaly, MSCRED, and DAGMM)**.

You can also train a common model without IGAD through a command like (in fact, drop out parameter '--IGN')
```
  python main.py --dataset {Dataset Name} --AD_Name {Model Name} --device {Specific Device}
```
For comprehensive experiments, you may choose:
```
  bash train_models_with_IGAD.sh
```
or
```
  bash train_models_without_IGAD.sh
```
to train and test models.
