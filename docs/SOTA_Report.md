# State of the Art (SOTA) & Project Synopsis Report

**Title of Project :-** PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering  
**Team Members :-** Abhiudhay Andotra  
**Guide / Supervisor :-** Dr. Bhupinder Singh  
**Registration Number :-** 12419388  
**Roll Number :-** 37  

---

## 1. Introduction

**Problem.** University course timetabling assigns courses, instructors, and student cohorts to a limited set of weekly time slots and rooms while satisfying hard feasibility constraints (no room double-booking, no instructor clashes, valid curriculum spread, and room capacity compliance) alongside soft quality objectives [1], [2]. Across a multi-disciplinary campus, scheduling scenarios vary sharply between specialized laboratory units, large auditorium-based lecture cohorts, and densely coupled cross-departmental elective structures. Describing each curriculum scenario rigorously yields 30 correlated descriptors spanning Course, Faculty, and Room constraints. High multicollinearity across these descriptors inflates Euclidean distances, obscures dominant structural bottlenecks, and destabilizes scenario clustering prior to solver configuration.

**Motivation.** Timetabling research is moving decisively toward real institutional benchmarks and data-driven solver decision support [1], [2], [3]. Real Curriculum-Based Course Timetabling (CB-CTT) instances across international suites (ITC-2007 Udine, FAU Erlangen, DDS-2008 Bari, EasyAcademy, UniUD, UUMCAS Malaysia, and ITC-Test) exhibit fundamentally different room inventories, elective overlaps, contact hours, and instructor unavailability constraints [2], [7]. Without systematic feature simplification, scheduling planners cannot interpret 30 interdependent constraint metrics concurrently or group heterogeneous curricula into actionable operational regimes.

**Research gap.** Three limitations remain in the current state of the art:
1. *Solver-centric isolation:* Most existing works design or tune a single optimization formulation (MILP, ASP, MaxSAT, or simulated annealing), yet no single solver dominates across all institutional regimes [3], [12].
2. *Supervision dependence in Instance Space Analysis (ISA):* Existing instance-space projections require expensive empirical solver-runtime matrices across candidate algorithms to construct low-dimensional coordinates [12], [13], [15].
3. *Variance-only PCA vulnerability:* Standard Principal Component Analysis (PCA) relies strictly on explained variance or Kaiser cutoffs [14], risking premature elimination of moderate-variance directions that govern real scheduling conflicts unless validated explicitly against held-out conflict outcomes.

**Objectives.**
- **O1 (Compile):** Build a 30-feature constraint dataset (10 Course, 10 Faculty, 10 Room descriptors) across **490 real-world curriculum scenarios** extracted from **61 standardized `.ectt` files** spanning **59 university semester instances** and **7 international benchmark suites**, while holding four empirically measured greedy MRV/DSATUR conflict outcomes strictly out of transformation and clustering [1], [7].
- **O2 (Reduce):** Apply SVD-based PCA inside a strictly leakage-free 5-fold cross-validation framework, selecting the latent dimension via **Horn's Parallel Analysis** ($k_{\text{PA}} = 7$) and a **one-standard-error conflict plateau rule** ($k^{*} = 9$), proving high retention of linear and non-linear conflict predictability relative to full 30-D features and supervised PLS [17], [18], [19].
- **O3 (Cluster):** Perform two-level clustering in the PCA-9 subspace—macro-regimes ($k = 2$) and finer operational archetypes ($k = 6$)—selecting $k$ via Gaussian Mixture BIC [21] constrained by bootstrap resampling stability ($\text{ARI}_{\text{boot}} \ge 0.85$) [22].
- **O4 (Validate and deliver):** Validate discovered archetypes against full-space 30-D K-Means, Ward hierarchical linkage [25], GMM, and withheld institutional metadata via ARI and NMI [22], [23], map each archetype to an actionable solver policy, verify with 11 automated tests, and deliver an interactive live web platform (**Scenario Atlas**).

---

## 2. Related Work / Literature Review

**Benchmarks and surveys.** Ceschia et al. [1] standardize six primary educational timetabling formulations and consolidate public `.ectt` benchmark repositories. Müller et al. [2] analyze large-scale real-world university timetabling in ITC-2019, highlighting complex mixes of room capacities, inter-building distances, and student sectioning. Gu et al. [3] review 95 integer-programming models (98\% IP prevalence vs. 34\% metaheuristics in mathematically modeled formulations) and advocate hybrid machine-learning/optimization decision pipelines.

**Solver families.** Mathematical programming improvements such as integer-programming cut frameworks [4] and Dantzig–Wolfe decomposition over daily course patterns [6] achieve strong bounds on standard curricula, while declarative paradigms including Answer Set Programming (`teaspoon`) [7] and iterative MaxSAT refinement (`UniCorT`) [10] handle complex logical side constraints cleanly. Fast heuristic and metaheuristic solvers—improved post-enrolment local search [5], Late Acceptance Hill-Climbing [8], and bi-criteria robustness simulated annealing [9], [16]—provide practical scalability, yet performance varies substantially across institutions.

**Instance characterization and algorithm selection.** Bellio et al. [11] extract structural CB-CTT instance features to tune simulated annealing parameters dynamically. Expanding on Smith-Miles et al. [15] and Muñoz et al. [13], De Coster et al. [12] apply Instance Space Analysis (ISA) to real and synthetic CB-CTT benchmarks, proving that different instance topologies favor distinct solvers—while still depending on supervised algorithm-performance matrices to derive projections.

**Dimensionality reduction.** PCA remains the canonical linear method for decorrelating tabular feature matrices via SVD [14], yet typical rules (Kaiser eigenvalue $> 1$ or fixed 85\% variance thresholds) ignore predictive conflict retention. By pairing Horn's Parallel Analysis [17] with cross-validated 1-SE conflict plateau selection [18] and PLS benchmarking [19], our work achieves a **70.0\% dimension reduction ($30 \rightarrow 9$ PCs)** on **490 real `.ectt` scenarios**, retaining **89.20\%** of linear conflict signal ($R^2 = 0.7548$ vs. $0.8463$) and **90.33\%** of non-linear Random Forest signal ($R^2 = 0.7774$ vs. $0.8607$), while reproducing full 30-D K-Means clusters at **$\text{ARI} = 0.9941$**.

### Table 1. Comparative Summary of Related Work

| Author, Year | Method | Dataset | Reported Metric | Findings / Limitation Addressed |
| :--- | :--- | :--- | :--- | :--- |
| Ceschia et al., 2023 [1] | Survey of six formulations & benchmark suites | Educational timetabling benchmarks | Bounds, runtime, search techniques | Enables reproducible benchmarking; lacks cross-scenario unsupervised typing. |
| Müller et al., 2025 [2] | Real-world ITC-2019 modeling & competition | ITC-2019 real university instances | Hard/soft penalty cost | Captures rich institutional diversity; no dimensionality reduction of constraint tables. |
| Gu et al., 2025 [3] | Systematic review of 95 IP + ML models | University course, class & exam | 98\% IP vs. 34\% metaheuristic usage | Identifies ML–IP hybrids as frontier; theoretical survey without empirical compression pipeline. |
| Fonseca et al., 2017 [4] | Integer programming relaxations & cuts | Educational timetabling benchmarks | Lower/upper solution cost | Solver-centric optimization; does not compress or cluster scenario geometry. |
| Goh et al., 2017 [5] | Improved local search for PE-CTT | Post-enrolment course benchmarks | Penalty reduction | Strong metaheuristic for one problem family; no structural scenario taxonomy. |
| Bagger et al., 2019 [6] | Dantzig–Wolfe decomposition (daily patterns) | CB-CTT benchmarks | Dual/primal bounds | Effective exact solver structure; does not map instance families prior to selection. |
| Banbara et al., 2019 [7] | Answer Set Programming (`teaspoon`) | Real CB-CTT `.ectt` benchmarks | Solved instances, solution cost | Supplies open-source `.ectt` corpus used here; evaluates ASP solver without PCA clustering. |
| Burke & Bykov, 2017 [8] | Late Acceptance Hill-Climbing heuristic | Benchmark optimization suite | Solution objective quality | General-purpose local search; unguided by curriculum constraint structure. |
| Akkan et al., 2022 [9] | Bi-criteria simulated annealing | Curriculum-based instances | Penalty cost & schedule robustness | Multi-objective metaheuristic tied to one formulation; ignores bottleneck clustering. |
| Lemos et al., 2022 [10] | `UniCorT`: iterative MaxSAT tool | University course instances | Satisfied hard/soft constraints | Practical MaxSAT deployment; lacks feature compression or scenario clustering. |
| Bellio et al., 2016 [11] | Feature-based SA parameter tuning | CB-CTT benchmarks | Tuned objective penalty | Links structural features to SA tuning; restricted to a single heuristic family. |
| De Coster et al., 2022 [12] | Instance Space Analysis (ISA) & ML | Real & synthetic CB-CTT | Solver performance footprints | Confirms no single solver dominates everywhere; requires prior multi-solver runtime logs. |
| Muñoz et al., 2018 [13] | Instance spaces for classification | ML benchmark datasets | Classifier footprint metrics | Demonstrates performance-footprint projection; dependent on labeled solver outcomes. |
| Jolliffe & Cadima, 2016 [14] | Comprehensive PCA review | Multi-domain tabular data | Variance explained | Standard SVD theory; classical cutoffs ignore downstream conflict-signal retention. |
| **Proposed Project (2026)** | **Dual-criterion PCA-9 + 2-level clustering** | **490 real `.ectt` scenarios (7 suites)** | **89.20\% linear / 90.33\% RF ret.; 0.9941 ARI** | **Solver-free compression ($30 \rightarrow 9$), validated archetypes ($k=6$), live web dashboard.** |

---

## 3. Methodology (Implemented & Validated)

### 3.1 Dataset
The implemented pipeline ingests **61 real `.ectt` university timetabling files** (`10.44 MB` in `data/raw_ectt/`) from the Potassco `teaspoon` repository [7], spanning **59 valid semester instances** and **7 international benchmark suites**, extracting **$N = 490$ curriculum scheduling scenarios** (capped at 80 per suite via balanced round-robin sampling):
- **DDS-2008 (Bari):** 80 scenarios (16.3%)
- **EasyAcademy:** 80 scenarios (16.3%)
- **FAU Erlangen:** 80 scenarios (16.3%)
- **ITC-2007 (Udine):** 80 scenarios (16.3%)
- **UniUD (Udine):** 80 scenarios (16.3%)
- **UUMCAS (Malaysia):** 80 scenarios (16.3%)
- **ITC-Test (Udine):** 10 scenarios (2.0%)

Each scenario contains **$p = 30$ numerical input descriptors** (10 Course, 10 Faculty, 10 Room features). To evaluate conflict predictability empirically without hardcoding labels inside PCA or clustering, a deterministic **greedy MRV/DSATUR lecture placement pass** simulates scheduling each `.ectt` graph and records four held-out conflict targets in $[0, 1]$: `room_clash_rate`, `faculty_overload_rate`, `unscheduled_course_risk`, and composite `scheduling_conflict_index`. Institutional suite (`reference_regime`) and semester filename (`department`) metadata are likewise withheld during modeling. A `--synthetic` fallback option and custom CSV upload mode are also preserved.

### 3.2 Algorithms
After median imputation, each column $j$ of $\mathbf{X} \in \mathbb{R}^{490 \times 30}$ is standardized and decomposed by SVD [14]:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j} \tag{1}$$

$$\mathbf{Z} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\top}, \quad \mathbf{T}_k = \mathbf{Z}\mathbf{V}_k, \quad \lambda_i = \frac{\sigma_i^2}{n - 1} \tag{2}$$

Dimensionality $k$ is governed by two rules: **Horn's Parallel Analysis** ($B = 80$ random Gaussian replicates, 95th percentile threshold $\lambda_j^{(95)}$) [17] and the **one-standard-error conflict plateau rule** over 5-fold cross-validated Ridge $R^2$ [18]:

$$k_{\text{PA}} = \max\left\{ i : \lambda_j > \lambda_j^{(95)} \ \forall\, j \le i \right\} \tag{3}$$

$$k^{*} = \min\left\{ k : R_{\text{CV}}^{2}(k) \ge R_{\max}^{2} - \text{SE}\!\left(R_{\max}^{2}\right) \right\} \tag{4}$$

With $k_{\text{sel}} = \max(k_{\text{PA}}, k^{*}) = \max(7, 9) = 9$, retention is computed as $\eta = R_{\text{CV}}^{2}(\text{PCA-}k) / R_{\text{CV}}^{2}(30\text{-D})$ across Ridge, Random Forest [20], and PLS-$k$ [19]. Clustering sweeps $k \in \{2,\dots,9\}$ across K-Means, Ward linkage [25], and GMM, selecting archetype granularity via BIC [21] subject to bootstrap 80\%-subsample stability ($\text{ARI}_{\text{boot}} \ge 0.85$), evaluated via Adjusted Rand Index [22], Normalized Mutual Information [23], and Silhouette width [24]:

$$\text{BIC} = p \ln n - 2 \ln \hat{L} \tag{5}$$

$$\text{ARI} = \frac{\text{Index} - \text{Expected}}{\text{Max} - \text{Expected}} \tag{6}$$

### 3.3 System Architecture
The implemented modular software architecture (`src/real_ectt_loader.py`, `src/data_generator.py`, `src/pca_pipeline.py`, `src/clustering.py`, `src/visualization.py`, `serve.py`, `web/index.html`) executes five cleanly decoupled stages:
1. **Stage 1 (`.ectt` Parser & Greedy MRV/DSATUR Evaluator):** Compiles 490 curriculum vectors across 30 features and extracts four withheld empirical conflict targets.
2. **Stage 2 (Leakage-Free Preprocessing & SVD-PCA):** Median imputation, z-score standardization, SVD orthogonal projection, Horn's Parallel Analysis ($k_{\text{PA}} = 7$), and 1-SE conflict plateau selection ($k^{*} = 9$, **70.0\% reduction**, **84.31\% variance**).
3. **Stage 3 (Signal Preservation Audit):** 5-fold CV benchmarking against full 30-D Ridge/RF and supervised PLS-9 (**89.20\% linear**, **90.33\% non-linear**, **89.33\% vs. PLS-9**).
4. **Stage 4 (Two-Level Clustering & Policy Mapping):** Macro-regime division ($k = 2$: **M0 Coupling & Enrollment-Led** 21.0\% vs. **M1 Lab & Infrastructure-Led** 79.0\%) and fine archetype discovery ($k = 6$: lowest stable GMM BIC `10137.99`, Silhouette `0.3664`, bootstrap ARI `0.9560`, nesting purity `95.31\%`), isolating institutional signatures such as FAU Erlangen (`80/80` in C3, highest conflict `0.2903`) and UUMCAS Malaysia (`76/80` in C5).
5. **Stage 5 (Scenario Atlas Delivery):** Static high-resolution publication charts (`outputs/figures/01_*.png`–`07_*.png`), interactive live dashboard (`https://int-396-project.onrender.com/`), and 8-slider real-time scenario simulator (`POST /api/simulate`).

### 3.4 Experimental Design & Validation Results
Every preprocessing transformer (`SimpleImputer`, `StandardScaler`, `PCA`) is fit strictly inside each training fold of 5-fold CV, verified by target-permutation tests producing $R_{\text{CV}}^2 \le 0$. Clustering in PCA-9 achieves **$\text{ARI} = 0.9941$ ($\text{NMI} = 0.9920$)** relative to full 30-D K-Means clustering, **$\text{ARI} = 0.7865$** against Ward hierarchical linkage, and **$\text{ARI} = 0.6741$** against GMM. Externally, discovered archetypes align over twice as strongly with institutional benchmark suite ($\text{ARI} = 0.3926$, $\text{NMI} = 0.5691$) as with raw semester instance filenames ($\text{ARI} = 0.1710$). All **11 automated unit and integration tests** (`python -m unittest discover -s tests -v`) pass after final updates.

### 3.5 Evaluation Plan & Current Implementation Status
- **PCA Outcomes:** $k_{\text{PA}} = 7$, $k^{*} = 9$, selected $k = 9$ (Kaiser = 8, 85\% variance = 10); 84.31\% cumulative variance; 70.0\% dimension reduction.
- **Signal Retention:** Linear Ridge $R^2 = 0.7548$ vs. $0.8463$ (**89.20\%**); Random Forest $R^2 = 0.7774$ vs. $0.8607$ (**90.33\%**); PLS-9 $R^2 = 0.8450$ (**89.33\%** oracle efficiency); Per-target retention: `unscheduled_course_risk` (95.74\%), `faculty_overload_rate` (90.57\%), `scheduling_conflict_index` (89.20\%), `room_clash_rate` (81.65\%).
- **Cluster Quality:** $k = 6$ archetypes (`C0`–`C5`), Silhouette `0.3664`, CH `154.40`, DB `1.0896`, GMM BIC `10137.99`, Bootstrap ARI `0.9560`, 30-D K-Means ARI `0.9941`.
- **Verification & Deployment:** 11/11 tests passing; live deployment running at `https://int-396-project.onrender.com/` and hosted at `https://github.com/AbhiudhayAndotra/INT--396-PROJECT`.

---

## 4. Work Plan and Timeline

| Phase | Target Period | Status |
| :--- | :--- | :--- |
| Literature Survey & Gap Analysis | Month 1 | Completed |
| Real `.ectt` Dataset Compilation & Greedy MRV/DSATUR Target Extraction | Month 2 | Completed |
| Leakage-Free PCA Design, Parallel Analysis & 1-SE Conflict Plateau | Month 3 | Completed |
| Two-Level Clustering, Robustness Audit, Dashboard & 11-Test Suite | Month 4 | Completed |
| Research Paper, PPT & SOTA Documentation Update on Real `.ectt` Data | Month 5 | Completed |
| Future: Live Integration with External MILP / ASP (`teaspoon`) Runtime Logs | Post-INT 396 | Planned |

---

## 5. References

[1] S. Ceschia, L. Di Gaspero, and A. Schaerf, “Educational timetabling: Problems, benchmarks, and state-of-the-art results,” *Eur. J. Oper. Res.*, vol. 308, no. 1, pp. 1–18, 2023.  
[2] T. Müller, H. Rudová, and Z. Müllerová, “Real-world university course timetabling at the International Timetabling Competition 2019,” *J. Scheduling*, vol. 28, pp. 247–267, 2025.  
[3] X. Gu, M. Krish, S. Sohail, S. Thakur, F. Sabrina, and Z. Fan, “From integer programming to machine learning: A technical review on solving university timetabling problems,” *Computation*, vol. 13, no. 1, p. 10, Jan. 2025.  
[4] G. H. G. Fonseca, H. G. Santos, E. G. Carrano, and T. J. R. Stidsen, “Integer programming techniques for educational timetabling,” *Eur. J. Oper. Res.*, vol. 262, no. 1, pp. 28–39, 2017.  
[5] S. L. Goh, G. Kendall, and N. R. Sabar, “Improved local search approaches to solve the post enrolment course timetabling problem,” *Eur. J. Oper. Res.*, vol. 261, no. 1, pp. 17–29, 2017.  
[6] N.-C. F. Bagger, M. Sørensen, and T. R. Stidsen, “Dantzig–Wolfe decomposition of the daily course pattern formulation for curriculum-based course timetabling,” *Eur. J. Oper. Res.*, vol. 272, no. 2, pp. 430–446, 2019.  
[7] M. Banbara et al., “teaspoon: Solving the curriculum-based course timetabling problems with answer set programming,” *Ann. Oper. Res.*, vol. 275, no. 1, pp. 3–37, 2019.  
[8] E. K. Burke and Y. Bykov, “The late acceptance hill-climbing heuristic,” *Eur. J. Oper. Res.*, vol. 258, no. 1, pp. 70–78, 2017.  
[9] C. Akkan, A. Gülcü, and Z. Kuş, “Bi-criteria simulated annealing for the curriculum-based course timetabling problem with robustness approximation,” *J. Scheduling*, vol. 25, no. 4, pp. 477–501, 2022.  
[10] A. Lemos, P. T. Monteiro, and I. Lynce, “Introducing UniCorT: An iterative university course timetabling tool with MaxSAT,” *J. Scheduling*, vol. 25, no. 4, pp. 371–390, 2022.  
[11] R. Bellio, S. Ceschia, L. Di Gaspero, A. Schaerf, and T. Urli, “Feature-based tuning of simulated annealing applied to the curriculum-based course timetabling problem,” *Comput. Oper. Res.*, vol. 65, pp. 83–92, 2016.  
[12] A. De Coster, N. Musliu, A. Schaerf, J. Schoisswohl, and K. Smith-Miles, “Algorithm selection and instance space analysis for curriculum-based course timetabling,” *J. Scheduling*, vol. 25, no. 1, pp. 35–58, 2022.  
[13] M. A. Muñoz, L. Villanova, D. Baatar, and K. Smith-Miles, “Instance spaces for machine learning classification,” *Mach. Learn.*, vol. 107, no. 1, pp. 109–147, 2018.  
[14] I. T. Jolliffe and J. Cadima, “Principal component analysis: A review and recent developments,” *Phil. Trans. R. Soc. A*, vol. 374, no. 2065, Art. no. 20150202, Apr. 2016.  
[15] K. Smith-Miles, D. Baatar, B. Wreford, and R. Lewis, “Towards objective measures of algorithm performance across instance space,” *Comput. Oper. Res.*, vol. 45, pp. 12–24, May 2014.  
[16] R. Lewis, “A survey of metaheuristic-based techniques for university timetabling problems,” *OR Spectrum*, vol. 30, no. 1, pp. 167–190, Jan. 2008.  
[17] J. L. Horn, “A rationale and test for the number of factors in factor analysis,” *Psychometrika*, vol. 30, no. 2, pp. 179–185, Jun. 1965.  
[18] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009.  
[19] S. Wold, M. Sjöström, and L. Eriksson, “PLS-regression: A basic tool of chemometrics,” *Chemometrics Intell. Lab. Syst.*, vol. 58, no. 2, pp. 109–130, Oct. 2001.  
[20] L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, Oct. 2001.  
[21] G. Schwarz, “Estimating the dimension of a model,” *Ann. Statist.*, vol. 6, no. 2, pp. 461–464, Mar. 1978.  
[22] L. Hubert and P. Arabie, “Comparing partitions,” *J. Classification*, vol. 2, no. 1, pp. 193–218, Dec. 1985.  
[23] N. X. Vinh, J. Epps, and J. Bailey, “Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance,” *J. Mach. Learn. Res.*, vol. 11, pp. 2837–2854, Oct. 2010.  
[24] P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, Nov. 1987.  
[25] J. H. Ward Jr., “Hierarchical grouping to optimize an objective function,” *J. Amer. Statist. Assoc.*, vol. 58, no. 301, pp. 236–244, Mar. 1963.
