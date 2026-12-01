# 14-Slide Presentation Prompt (Real `.ectt` Benchmark Edition)

Create a clean, academic 14-slide widescreen (16:9) engineering presentation for **INT 396 Project Defense** using the dark navy (`#19295A`), emerald green (`#168769`), and burnt sienna (`#9E321B`) academic visual theme. Do not invent any metrics — use **only** the verified figures and statistics below.

---

### **Slide 1: Title Slide**
- **Eyebrow:** `INT 396 · PROJECT DEFENSE`
- **Title:** `PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering`
- **Subtitle:** `End-to-End Dimensionality Reduction, Signal Validation & Scenario Archetype Discovery on 490 Real University .ectt Curricula`
- **Author & Institution:**
  - `Abhiudhay Andotra · Registration No. 12419388 · Roll No. 37`
  - `Guide / Supervisor: Dr. Bhupinder Singh`
  - `Department of Computer Science and Engineering, Lovely Professional University, Phagwara, Punjab, India`

---

### **Slide 2: Problem & Motivation**
- **Heading:** `PROBLEM & MOTIVATION — Why multi-institutional timetabling needs structural simplification`
- **Context:** Multi-disciplinary universities schedule diverse curriculum topologies simultaneously: specialized laboratory tracks, congested lecture halls, and cross-departmental elective cliques. Raw constraint profiles require 30 correlated Course, Faculty, and Room descriptors.
- **3 Core Challenges (3 numbered cards):**
  1. **Severe Multicollinearity:** Contact hours, cohort concurrency, evening overflow, and room pressure co-vary strongly, inflating Euclidean distances and distorting clustering.
  2. **Planner Interpretability Overload:** Evaluating 30 interdependent descriptors per department makes solver tuning opaque.
  3. **Variance-Only PCA Risk:** Traditional cutoffs (Kaiser / fixed variance) can discard lower-variance axes that actually govern real scheduling conflicts.

---

### **Slide 3: Project Objectives**
- **Heading:** `PROJECT OBJECTIVES — A leakage-free four-stage framework`
- **4 Numbered Pillars:**
  - `01 Compile`: Extract 30 structural features (10 Course, 10 Faculty, 10 Room) across **490 real curriculum scenarios** from **61 `.ectt` files** (`59` university instances, `7` suites), holding 4 greedy MRV/DSATUR conflict outcomes strictly out of inputs.
  - `02 Reduce`: Compress features with SVD-PCA inside zero-leakage 5-fold CV using Horn's Parallel Analysis (`k_PA = 7`) and a 1-SE conflict plateau rule (`k* = 9`).
  - `03 Cluster`: Discover two macro-regimes (`k = 2`) and six stable operational archetypes (`k = 6`, BIC + bootstrap ARI >= `0.85`).
  - `04 Validate & Deliver`: Audit conflict retention against 30-D and PLS-9, validate clusters via ARI/NMI, map solver policies, and deploy **Scenario Atlas**.

---

### **Slide 4: Real `.ectt` Dataset & Feature Taxonomy**
- **Heading:** `REAL BENCHMARK DATASET — 490 curricula across 7 university suites & 30 features`
- **Benchmark Corpus (from Potassco teaspoon, 61 `.ectt` files, 10.44 MB):**
  - `DDS-2008 (Bari)` (80), `EasyAcademy` (80), `FAU Erlangen` (80), `ITC-2007 (Udine)` (80), `UniUD (Udine)` (80), `UUMCAS (Malaysia)` (80), `ITC-Test (Udine)` (10) -> **490 real scenarios across 59 semester instances**.
- **3 Domain Feature Cards (10 each):**
  - **Course (10):** `num_courses`, `core_course_ratio`, `elective_overlap_density`, `cross_dept_enrollment_rate`, `lab_session_ratio`, `tutorial_session_ratio`, `avg_weekly_contact_hours`, `credit_load_variance`, `prerequisite_chain_depth`, `max_concurrent_cohorts`.
  - **Faculty (10):** `num_faculty`, `student_faculty_ratio`, `adjunct_faculty_ratio`, `faculty_availability_scarcity`, `max_consecutive_hours_pressure`, `multi_dept_shared_faculty_ratio`, `preferred_morning_slot_bias`, `unavailable_slot_fraction`, `research_leave_fraction`, `prep_load_diversity`.
  - **Room (10):** `num_rooms`, `room_utilization_pressure`, `specialized_lab_dependency`, `large_hall_bottleneck_ratio`, `av_equipment_requirement_rate`, `accessibility_constraint_rate`, `campus_travel_gap_penalty`, `min_room_capacity_slack`, `back_to_back_room_switch_rate`, `evening_slot_overflow_rate`.
- **Held-Out Empirical Conflict Targets (Greedy MRV/DSATUR pass):**
  - `scheduling_conflict_index`, `room_clash_rate`, `faculty_overload_rate`, `unscheduled_course_risk`.

---

### **Slide 5: Methodology — Leakage-Free PCA & Component Selection**
- **Heading:** `METHODOLOGY — Dual-criterion SVD-PCA dimensionality selection`
- **Pipeline flow badges:** `Median Imputation` -> `Z-Score Standardization` -> `SVD-PCA`
- **Key Points:**
  - **Zero CV Leakage:** Imputer, scaler, and PCA fit strictly inside training folds of 5-fold CV (verified on shuffled targets).
  - **Horn's Parallel Analysis (80 replicates, 95th percentile):** `k_PA = 7` (`lambda_7 = 1.3796 > 1.2502`).
  - **1-SE Conflict Plateau (5-fold CV Ridge R^2):** `k* = 9` (`R^2` rises from `0.7368` at `k=8` to `0.7548` at `k=9`, within 1 SE `0.0057` of peak `0.7612`).
  - **Selected Dimension:** `k = max(7, 9) = 9` PCs (**70.0% reduction**, `30 -> 9`, **84.31% cumulative variance**; Kaiser `8`, 85%-var `10`).
- **Right visual:** `outputs/figures/01_pca_scree_and_parallel_analysis.png`

---

### **Slide 6: Methodology Flowchart**
- **Heading:** `METHODOLOGY FLOWCHART — From 61 .ectt files to archetypes and solver strategies`
- **Full-slide visual:** Updated experimental data-flow diagram (`1 Compile .ectt data` -> `2 Fold loop 5-fold CV` -> `3 Select k=9` -> `4 Project 490 scenarios` -> `5 Retention audit (Ridge 89.2%, RF 90.3%)` -> `>= 85% retained?` -> `6 Two-level clustering (k=2..9)` -> `7 Select k=6 (boot ARI 0.956)` -> `8 External validation (30-D ARI 0.9941)` -> `9 Profiles & Solver Policy` -> `10 Scenario Atlas + 11 tests`).

---

### **Slide 7: Interpreting the Leading Principal Components**
- **Heading:** `INTERPRETING THE COMPONENTS — Nine orthogonal axes explain 84.31% variance`
- **Left Callouts:**
  - **PC1 (28.90%, `r = -0.679`):** Contact-hour & cohort concurrency (`+0.8223 avg_weekly_contact_hours`, `+0.7873 cohorts`, `+0.7472 evening_overflow`) vs. specialized lab dependency (`-0.8052`).
  - **PC2 (13.28%, `r = +0.369`):** Cross-dept elective coupling (`+0.8117 elective_overlap_density`, `+0.6765 morning_bias`, `+0.6461 cross_dept`) vs. closed core curricula (`-0.6461 core_course_ratio`).
  - **PC3 (10.38%, `r = +0.263`):** Scale & accessibility complexity (`+0.8345 num_courses`, `+0.7795 num_faculty`, `+0.6131 accessibility`).
  - **PC4 (9.12%, `r = -0.057`):** Physical room capacity (`+0.6503 num_rooms`) vs. research leave (`-0.5371`).
- **KPI Badges:** `70.0% fewer dimensions (30 -> 9)` | `84.31% variance captured`
- **Right visual:** `outputs/figures/02_pca_loadings_and_biplot.png`

---

### **Slide 8: Conflict-Signal Preservation Audit**
- **Heading:** `CONFLICT-SIGNAL PRESERVATION — PCA-9 keeps 89%–90% predictive power unsupervised`
- **KPI Hero Metrics:**
  - **89.20% Ridge Linear Retention:** CV `R^2 = 0.7548` (PCA-9) vs. `0.8463` (Full 30-D), Spearman `rho = 0.8056`.
  - **90.33% Random Forest Retention:** Non-linear CV `R^2 = 0.7774` (PCA-9) vs. `0.8607` (Full 30-D).
  - **89.33% of Supervised PLS-9 (`0.8450`):** Achieved strictly without seeing conflict targets.
- **Per-Target Ridge Retention:** `unscheduled_course_risk` `95.74%`, `faculty_overload_rate` `90.57%`, `scheduling_conflict_index` `89.20%`, `room_clash_rate` `81.65%`.
- **Right visual:** `outputs/figures/03_conflict_signal_preservation.png`

---

### **Slide 9: Two-Level Clustering Selection (`k = 2..9`)**
- **Heading:** `TWO-LEVEL CLUSTERING — Macro regimes & stable operational archetypes`
- **Summary Cards:**
  - **Macro M0 · Coupling & Enrollment-Led (`k = 2`):** `103` scenarios (`21.0%`), course coupling `z = +0.46`, mean conflict `0.2841`.
  - **Macro M1 · Lab & Infrastructure-Led (`k = 2`):** `387` scenarios (`79.0%`), mean conflict `0.1110`.
  - **Archetype Selection (`k = 6`):** Lowest stable **GMM BIC (`10137.99`)**, global **Silhouette peak (`0.3664`)**, **CH Index (`154.40`)**, lowest **DB Index (`1.0896`)**, **bootstrap ARI = `0.9560` (>= `0.85`)**, **macro nesting purity = `95.31%`**.
- **Bottom visual:** `outputs/figures/04_clustering_model_selection.png`

---

### **Slide 10: Discovered Archetypes & Solver Policies (`C0`–`C5`)**
- **Heading:** `DISCOVERED ARCHETYPES — Six institutional regimes mapped to solver policies`
- **6 Compact Archetype Rows:**
  - **C0 (`8.6%`, `n=42`, M1):** High-Enrollment Lecture Crunch — conflict `0.2096`, fac overload `0.4879` (EasyAcademy/Bari) -> *Anchor auditorium pools; stagger faculty windows*.
  - **C1 (`12.7%`, `n=62`, M1):** Low-Contention Balanced I — conflict `0.0884` (Bari/EasyAcademy) -> *Fast standard IP / SA*.
  - **C2 (`45.5%`, `n=223`, M1):** Core Lecture Balanced — conflict `0.1164`, room clash `0.0608` (ITC-2007/UniUD/Bari) -> *Standard solver + DSATUR warm-start*.
  - **C3 (`16.3%`, `n=80`, M0):** Cross-Dept Faculty Pressure — **highest conflict `0.2903`, room clash `0.4035`, fac overload `0.5319`** (**`80/80` FAU Erlangen!**) -> *Clique ASP/MaxSAT & shared-faculty co-optimization*.
  - **C4 (`1.0%`, `n=5`, M1):** Specialized High-Clash Niche — room clash `0.2267` -> *Pre-assign constrained rooms*.
  - **C5 (`15.9%`, `n=78`, M1):** High-Load Space Crunch — conflict `0.1031`, near-zero lab clash `0.0031` (**`76/80` UUMCAS Malaysia!**) -> *Daily pattern Dantzig–Wolfe / compact MILP*.
- **Dual bottom visuals:** `outputs/figures/05_scenario_clusters_pca_space.png` and `outputs/figures/06_cluster_profiles_heatmap.png`

---

### **Slide 11: Robustness & External Institutional Validation**
- **Heading:** `ROBUSTNESS & EXTERNAL VALIDATION — Near-lossless geometry & genuine benchmark discovery`
- **Metrics Grid:**
  - **`0.9941` (`NMI = 0.9920`)**: PCA-9 vs. Full 30-D K-Means Agreement (**virtually lossless cluster geometry after 70% reduction**).
  - **`0.9560`**: Bootstrap 80%-Subsample Stability ARI (25 replicates).
  - **`0.7865`**: PCA-9 K-Means vs. Ward Hierarchical Linkage (`cophenetic r = 0.6465`).
  - **`0.6741`**: PCA-9 K-Means vs. Gaussian Mixture Model.
  - **`0.3926` (`NMI = 0.5691`)**: Archetypes vs. Withheld Institutional Suite (vs. **`0.1710`** against individual semester filenames) — recovering FAU Erlangen (`80/80` in C3) & UUMCAS (`76/80` in C5) cleanly.
- **Right visual:** `outputs/figures/07_archetype_vs_true_regime.png`

---

### **Slide 12: Live Interactive Platform (`Scenario Atlas`) & Verification**
- **Heading:** `LIVE INTERACTIVE PLATFORM & VERIFICATION — Scenario Atlas running live on real .ectt data`
- **Architecture:** Zero-framework Python HTTP microservice (`serve.py`) + HTML5 Canvas/SVG dashboard (`web/index.html`).
- **Interactive Capabilities:**
  - Toggle live between **Real University `.ectt` (490)** and **Synthetic Benchmark (250)** datasets, or run **Compile -> PCA -> Cluster** steps interactively.
  - Switch clustering algorithms (**K-Means / Ward / GMM**) and axes (**PC1-PC2 / PC1-PC3 / PC2-PC3**) in real time.
  - **8-Slider Department Scenario Simulator (`POST /api/simulate`)** projects new scenarios into PCA-9 space and outputs predicted conflict index & solver strategy.
- **Verification Badge:** **`11 / 11` Automated Unit & Integration Tests Passing** (schema integrity on 61 `.ectt` files, orthogonality `< 10^-10`, zero CV leakage on shuffled targets, retention >= 85%, full-space ARI >= 0.90, API contract checks).

---

### **Slide 13: Limitations, Future Work & Conclusion**
- **Heading:** `LIMITATIONS, FUTURE WORK & CONCLUSION`
- **Limitations:**
  - Held-out conflict rates come from a fast greedy MRV/DSATUR placement heuristic rather than multi-hour MILP/ASP optimality logs.
  - Overlapping institutional workloads create smooth boundary transitions (Silhouette `0.3664`), favoring probabilistic GMM posteriors near borders.
  - Linear SVD-PCA prioritizes direct interpretability over non-linear manifold embeddings.
- **Future Work:** Integrate exact solver runtime telemetry from Potassco `teaspoon` ASP and `UniCorT` MaxSAT logs to close the automated algorithm-selection loop.
- **Key Takeaway:** **70.0% fewer dimensions (`30 -> 9` PCs)** across **490 real university curricula** preserves **89.20%–90.33% of conflict predictability** and **0.9941 clustering fidelity**, delivering six interpretable, solver-ready archetypes.

---

### **Slide 14: Code, Data & Live Demo**
- **Heading:** `CODE, DATASET & LIVE DEMO`
- **GitHub Repository:** `https://github.com/AbhiudhayAndotra/INT--396-PROJECT`
- **Live Deployed App (Render):** `https://int-396-project.onrender.com/`
- **Real Benchmark Dataset Source:** `https://github.com/potassco/teaspoon` (`bench/*_ectt`, 61 files)
- **Footer:** `Abhiudhay Andotra · Reg. No. 12419388 · Department of Computer Science & Engineering, Lovely Professional University · Thank you`
