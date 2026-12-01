# PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering

## Objectives
1. Compile a 30-feature constraint dataset (10 course, 10 faculty, 10 room features) for 250 department-term scenarios across 10 departments, keeping conflict outcomes separate from the input features.
2. Reduce the feature space with PCA, choosing the number of components by parallel analysis and by where cross-validated conflict prediction plateaus, and check retention against a 95% target with PLS as a supervised benchmark.
3. Cluster the reduced scenarios at two levels (macro-regimes and finer archetypes), and validate the clusters against ground-truth scenario types, full-space clustering, and resampling stability.

## 1. Dataset
- **Scenarios:** 250 department-term scenarios across **10** departments
- **Constraint features:** 30 (Course 10, Faculty 10, Room 10)
- **Held-out conflict outcomes:** scheduling conflict index, room clash rate, faculty overload rate, unscheduled course risk (never used as PCA input)

## 2. PCA Reduction & Conflict-Signal Preservation
- **Selected components:** **4** of 30 (**86.7% reduction**), explaining 77.4% of variance
- **Selection rule:** manual override
- Kaiser criterion would keep 5; an 85% variance threshold would keep 7. The variance threshold is *not* used, because components beyond PC4 add variance but almost no conflict signal (see the per-component table).

### Conflict prediction (5-fold CV, scaler + PCA fit inside each training fold)
| Model | All 30 features | PCA-4 | Retention |
| --- | ---: | ---: | ---: |
| Ridge (linear) | 0.8563 | 0.8183 | **95.5%** |
| Random forest (nonlinear) | 0.7514 | 0.7575 | **100.8%** |
| PLS-4 (supervised benchmark) | – | 0.8383 | PCA reaches **97.6%** of PLS |

PLS chooses its components *using* the conflict index, so it shows roughly the best a 4-component summary could do. PCA gets close without ever seeing conflict labels.

### Retention for every conflict outcome (Ridge)
| Outcome | All 30 features | PCA-4 | Retention |
| --- | ---: | ---: | ---: |
| scheduling conflict index | 0.8563 | 0.8183 | 95.5% |
| room clash rate | 0.9409 | 0.9083 | 96.5% |
| faculty overload rate | 0.9314 | 0.8991 | 96.5% |
| unscheduled course risk | 0.8327 | 0.8088 | 97.1% |

### Conflict signal per component
| Component | Variance | Correlation with conflict index | Kept |
| --- | ---: | ---: | :---: |
| PC1 | 42.8% | -0.402 | ✓ |
| PC2 | 16.3% | +0.725 | ✓ |
| PC3 | 11.4% | -0.185 | ✓ |
| PC4 | 7.0% | +0.323 | ✓ |
| PC5 | 4.8% | -0.009 |  |
| PC6 | 2.7% | -0.085 |  |
| PC7 | 1.8% | +0.012 |  |
| PC8 | 1.6% | +0.021 |  |

### Top feature loadings (PC1–PC3)
| Component | Feature | Domain | Loading |
| --- | --- | --- | ---: |
| PC1 | `lab_session_ratio` | Course | +0.9555 |
| PC1 | `specialized_lab_dependency` | Room | +0.9403 |
| PC1 | `avg_weekly_contact_hours` | Course | +0.9386 |
| PC1 | `multi_dept_shared_faculty_ratio` | Faculty | -0.8953 |
| PC1 | `elective_overlap_density` | Course | -0.8942 |
| PC2 | `evening_slot_overflow_rate` | Room | +0.7002 |
| PC2 | `faculty_availability_scarcity` | Faculty | +0.6829 |
| PC2 | `min_room_capacity_slack` | Room | -0.6600 |
| PC2 | `large_hall_bottleneck_ratio` | Room | +0.6229 |
| PC2 | `room_utilization_pressure` | Room | +0.5926 |
| PC3 | `large_hall_bottleneck_ratio` | Room | +0.5723 |
| PC3 | `av_equipment_requirement_rate` | Room | +0.5634 |
| PC3 | `unavailable_slot_fraction` | Faculty | -0.5520 |
| PC3 | `faculty_availability_scarcity` | Faculty | -0.5380 |
| PC3 | `max_consecutive_hours_pressure` | Faculty | -0.5336 |

## 3. Scheduling Scenario Clustering (PCA-reduced space)
- **Macro level:** k = 2 (silhouette 0.383; the global silhouette optimum across k = 2–9 is k = 2)
- **Archetype level:** k = **4**, chosen by lowest Gaussian-mixture BIC among k >= 3 with bootstrap stability >= 0.80
- Archetypes nest inside macro-regimes with **96.8%** purity

### Macro-regimes
| Regime | Scenarios | Archetypes | Lab & room z | Course coupling z | Mean conflict |
| --- | ---: | --- | ---: | ---: | ---: |
| M0 · Lab & Infrastructure-Led | 146 (58.4%) | C1, C2 | +0.61 | -0.69 | 0.6451 |
| M1 · Coupling & Enrollment-Led | 104 (41.6%) | C0, C3 | -0.86 | +0.97 | 0.7023 |

### Scheduling archetypes
| Cluster | Archetype | Macro | Scenarios | Mean conflict | Top departments | Recommended solver strategy |
| :---: | --- | :---: | ---: | ---: | --- | --- |
| C0 | Peak-Load Faculty & Lecture Crunch | M1 | 36 (14.4%) | 0.7262 | Business & Economics, Computer Science | Anchor large lectures in auditorium pools, then spread faculty load across extended bands; cap consecutive hours. |
| C1 | Specialized Lab & Infrastructure Bottleneck | M0 | 93 (37.2%) | 0.6697 | Mechanical Engineering, Architecture & Design | Pre-allocate constrained labs/studios before general classrooms; enforce room-type sharing pools. |
| C2 | Low-Contention Balanced Regime | M0 | 51 (20.4%) | 0.5900 | Physics, Computer Science | Standard constraint solver with soft preference optimization and minimal slack buffering. |
| C3 | Multi-Domain Interdisciplinary Pressure | M1 | 70 (28.0%) | 0.6958 | Data & Cognitive Science, Mathematics | Co-optimize cross-departmental elective cliques, shared faculty windows, and lab/room contention jointly. |

### Cluster quality & robustness
| Check | Value | Reading |
| --- | ---: | --- |
| Silhouette (archetypes) | 0.334 | moderate separation, typical for overlapping real-world regimes |
| Davies-Bouldin | 1.189 | lower is better |
| PCA-space vs. full 30-D clustering (ARI) | 0.941 | reduction barely changes the clusters |
| K-Means vs. Ward (ARI) | 0.773 | agreement across algorithms |
| K-Means vs. GMM (ARI) | 0.664 | agreement across algorithms |
| Bootstrap stability (ARI, 80% subsamples) | 0.850 | ≥ 0.80 required |

### External validation (ground truth used only after clustering)
- **ARI vs. true scenario type:** 0.572 (NMI 0.514)
- **ARI vs. department:** 0.269 (NMI 0.456)
- The archetypes match true scenario types better than departments, so they capture scheduling structure rather than department identity. Across the sweep, agreement with scenario type peaks at k = 4; past that, extra clusters start splitting by department instead (see Figure 04).

## 4. Method notes
- **No leakage:** imputation, scaling and PCA are refit inside every cross-validation training fold.
- **Component selection** uses two independent criteria (parallel analysis for structure, the one-standard-error rule for conflict signal) and takes the larger. The variance threshold is reported but not used.
- **Cluster count** is chosen only from internal criteria (GMM BIC with a bootstrap-stability floor). Ground-truth labels are used only afterwards, for validation.

## 5. Limitations
- **Synthetic data.** Scenarios come from a generator with known latent factors, and the conflict outcomes are calculated from the input features. High conflict-prediction R² is therefore partly built in. The useful result is the *relative* comparison (PCA vs. full space vs. PLS), not the absolute R².
- **Scenario type is tied to department** in the generator (about 65% of scenarios take their department's typical type), so ARI against scenario type and against department are not independent.
- **PCA is linear.** The nonlinear model's retention stays at or above 100%, which suggests little nonlinear conflict structure is lost, but kernel PCA or UMAP were not tested.
- **Moderate silhouette (~0.3–0.4).** Scheduling regimes overlap; archetypes should be read as regions of a continuum, not sharply separated types.
- **Future work:** extract the same 30 features from real university instances (for example International Timetabling Competition 2019) and replace the formula-based conflict index with violations measured by actually running a solver.

## Figures
1. Scree plot & parallel analysis
2. Loadings & biplot
3. Conflict-signal preservation (PCA vs PLS)
4. Cluster-count selection & external validation
5. Scenario map
6. Archetype fingerprints
7. Archetypes vs. true scenario types
