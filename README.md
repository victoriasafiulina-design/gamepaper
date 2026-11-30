
The Heart as a Metabolic Ecosystem

Source code to reproduce numerical experiments, tables, and figures for the article:
Gonotkov M. A., Safiulina V. F. The Heart as a Metabolic Ecosystem: A New Concept of Cellular Competition and Cooperation // Institute of Physiology, Komi Science Centre, Ural Branch, Russian Academy of Sciences, Syktyvkar, Russia.

Model Overview

A 2D spatially distributed reaction-diffusion model of the myocardium (64 × 64 lattice, toroidal topology, 30 × 30 mm) simulating interstitial substrate diffusion (R), Michaelis–Menten uptake kinetics, adaptive priority competition (α), and cooperative lateral transfer of intracellular energy capital (M) via gap junctions (\(G_{\text{base}}\)) across four cell populations (cardiomyocytes, fibroblasts, endotheliocytes, and resident stromal immune cells), calibrated via \(M \leftrightarrow [\text{ATP}] \leftrightarrow \text{APD}_{90}\).

Repository Contents

• <model1.py> — runs all six scenarios (Normal, Fibrosis (CAF), Infarction, Inflammation, Arrhythmia, HFpEF; RNG_SEED = 20240501), validates \(M \leftrightarrow [\text{ATP}] \leftrightarrow \text{APD}_{90}\) calibration, computes initial metabolic demand shares \(Q_{\text{ct}}\%\) (Fig. 1), outputs summary metrics (Tables 1–2, actual_S1.json, actual_S2.json), performs \(G_{\text{base}}\) sensitivity analysis (Table 3, sens_rel.json), and generates spatial M maps (fig_metabolic_6maps.png, supp_fig_S2_gbase_sensitivity.png, supp_fig_S3_intermediate.png).
• <modelmask.py> — generates three-row spatial maps (Fig. 3: cell type distribution cm, scenario mask J or γ, and steady-state metabolic capital M at t = 1200) for all six scenarios (fig_3rows_all6.png) and key regimes (fig_3rows_key3.png).

Requirements & Execution

Requires Python 3.11+, numpy, scipy, and matplotlib (ipython optional for inline display).
bash
pip install numpy scipy matplotlib
python <script_1.py>
python <script_2.py>
Используйте код с осторожностью.

Funding & Contact

• Funding: State Assignment No. FUUU-2022-0068 (Reg. No. 122040100036-3).
• Correspondence: Victoria F. Safiulina (victoria.safiulina@gmail.com, ORCID: 0009-0004-0994-4494), Mikhail A. Gonotkov (mikhail.gonotkov@list.ru).
