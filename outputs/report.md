# PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering

## Objectives
1. Compile a 30-feature constraint dataset (10 course, 10 faculty, 10 room features) for 490 department-term scenarios across 59 departments, keeping conflict outcomes separate from the input features.
2. Reduce the feature space with PCA, choosing the number of components by parallel analysis and by where cross-validated conflict prediction plateaus, and check retention against a 95% target with PLS as a supervised benchmark.
3. Cluster the reduced scenarios at two levels (macro-regimes and finer archetypes), and validate the clusters against ground-truth scenario types, full-space clustering, and resampling stability.

## 1. Dataset
- **Scenarios:** 490 department-term scenarios across **59** departments
- **Constraint features:** 30 (Course 10, Faculty 10, Room 10)
- **Held-out conflict outcomes:** scheduling conflict index, room clash rate, faculty overload rate, unscheduled course risk (never used as PCA input)

## 2. PCA Reduction & Conflict-Signal Preservation
- **Selected components:** **9** of 30 (**70.0% reduction**), explaining 84.3% of variance
- **Selection rule:** max(parallel analysis = 7, conflict-signal plateau by one-standard-error rule = 9)
- Kaiser criterion would keep 8; an 85% variance threshold would keep 10. The variance threshold is *not* used, because components beyond PC9 add variance but almost no conflict signal (see the per-component table).

### Conflict prediction (5-fold CV, scaler + PCA fit inside each training fold)
| Model | All 30 features | PCA-9 | Retention |
| --- | ---: | ---: | ---: |
| Ridge (linear) | 0.8463 | 0.7548 | **89.2%** |
| Random forest (nonlinear) | 0.8607 | 0.7774 | **90.3%** |
| PLS-9 (supervised benchmark) | – | 0.8450 | PCA reaches **89.3%** of PLS |

PLS chooses its components *using* the conflict index, so it shows roughly the best a 9-component summary could do. PCA gets close without ever seeing conflict labels.

### Retention for every conflict outcome (Ridge)
| Outcome | All 30 features | PCA-9 | Retention |
| --- | ---: | ---: | ---: |
| scheduling conflict index | 0.8463 | 0.7548 | 89.2% |
| room clash rate | 0.9554 | 0.7801 | 81.7% |
| faculty overload rate | 0.8084 | 0.7322 | 90.6% |
| unscheduled course risk | 0.1044 | 0.0999 | 95.7% |

### Conflict signal per component
| Component | Variance | Correlation with conflict index | Kept |
| --- | ---: | ---: | :---: |
| PC1 | 28.9% | -0.679 | ✓ |
| PC2 | 13.3% | +0.369 | ✓ |
| PC3 | 10.4% | +0.263 | ✓ |
| PC4 | 9.1% | -0.057 | ✓ |
| PC5 | 6.9% | -0.183 | ✓ |
| PC6 | 4.9% | +0.164 | ✓ |
| PC7 | 4.6% | -0.070 | ✓ |
| PC8 | 3.4% | +0.099 | ✓ |

### Top feature loadings (PC1–PC3)
| Component | Feature | Domain | Loading |
| --- | --- | --- | ---: |
| PC1 | `avg_weekly_contact_hours` | Course | +0.8223 |
| PC1 | `specialized_lab_dependency` | Room | -0.8052 |
| PC1 | `max_concurrent_cohorts` | Course | +0.7873 |
| PC1 | `evening_slot_overflow_rate` | Room | +0.7472 |
| PC1 | `room_utilization_pressure` | Room | +0.7356 |
| PC2 | `elective_overlap_density` | Course | +0.8117 |
| PC2 | `preferred_morning_slot_bias` | Faculty | +0.6765 |
| PC2 | `cross_dept_enrollment_rate` | Course | +0.6461 |
| PC2 | `core_course_ratio` | Course | -0.6461 |
| PC2 | `multi_dept_shared_faculty_ratio` | Faculty | +0.5217 |
| PC3 | `num_courses` | Course | +0.8345 |
| PC3 | `num_faculty` | Faculty | +0.7795 |
| PC3 | `accessibility_constraint_rate` | Room | +0.6131 |
| PC3 | `back_to_back_room_switch_rate` | Room | +0.4422 |
| PC3 | `room_utilization_pressure` | Room | -0.3837 |

## 3. Scheduling Scenario Clustering (PCA-reduced space)
- **Macro level:** k = 2 (silhouette 0.284; the global silhouette optimum across k = 2–9 is k = 6)
- **Archetype level:** k = **6**, chosen by lowest Gaussian-mixture BIC among k >= 3 with bootstrap stability >= 0.85
- Archetypes nest inside macro-regimes with **95.3%** purity

### Macro-regimes
| Regime | Scenarios | Archetypes | Lab & room z | Course coupling z | Mean conflict |
| --- | ---: | --- | ---: | ---: | ---: |
| M0 · Coupling & Enrollment-Led | 103 (21.0%) | C3 | -0.26 | +0.46 | 0.2841 |
| M1 · Lab & Infrastructure-Led | 387 (79.0%) | C0, C1, C2, C4, C5 | +0.07 | -0.12 | 0.1110 |

### Scheduling archetypes
| Cluster | Archetype | Macro | Scenarios | Mean conflict | Top departments | Recommended solver strategy |
| :---: | --- | :---: | ---: | ---: | --- | --- |
| C0 | High-Enrollment Lecture Hall Crunch | M1 | 42 (8.6%) | 0.2096 | DDS-2008 (Bari): Bari-IIsem-2008, EasyAcademy: EasyAcademy11 | Anchor large-cohort lectures in auditorium pools first, then pack tutorials/electives around them. |
| C1 | Low-Contention Balanced Regime | M1 | 62 (12.7%) | 0.0884 | DDS-2008 (Bari): Salerno-IIsem-2008, EasyAcademy: EasyAcademy4 | Standard constraint solver with soft preference optimization and minimal slack buffering. |
| C2 | Low-Contention Balanced Regime (variant 2) | M1 | 223 (45.5%) | 0.1164 | DDS-2008 (Bari): Salerno-IIsem-2008, UniUD (Udine): Ing0809-1 | Standard constraint solver with soft preference optimization and minimal slack buffering. |
| C3 | Faculty-Constrained Cross-Dept Regime | M0 | 80 (16.3%) | 0.2903 | FAU Erlangen: erlangen2014_1, FAU Erlangen: erlangen2012_1 | Lock shared-faculty windows early and relax morning-only soft preferences via split-day blocks. |
| C4 | Low-Contention Balanced Regime (variant 3) | M1 | 5 (1.0%) | 0.1425 | DDS-2008 (Bari): Lettere-IIsem-2008, EasyAcademy: EasyAcademy5 | Standard constraint solver with soft preference optimization and minimal slack buffering. |
| C5 | High-Load Lab & Space Crunch | M1 | 78 (15.9%) | 0.1031 | UUMCAS (Malaysia): uumCAS, DDS-2008 (Bari): TestUD | Schedule specialized lab blocks first; stagger lab sections across afternoon/evening bands. |

### Cluster quality & robustness
| Check | Value | Reading |
| --- | ---: | --- |
| Silhouette (archetypes) | 0.366 | moderate separation, typical for overlapping real-world regimes |
| Davies-Bouldin | 1.090 | lower is better |
| PCA-space vs. full 30-D clustering (ARI) | 0.994 | reduction barely changes the clusters |
| K-Means vs. Ward (ARI) | 0.786 | agreement across algorithms |
| K-Means vs. GMM (ARI) | 0.674 | agreement across algorithms |
| Bootstrap stability (ARI, 80% subsamples) | 0.956 | ≥ 0.80 required |

### External validation (ground truth used only after clustering)
- **ARI vs. true scenario type:** 0.393 (NMI 0.569)
- **ARI vs. department:** 0.171 (NMI 0.477)
- The archetypes match true scenario types better than departments, so they capture scheduling structure rather than department identity. Across the sweep, agreement with scenario type peaks at k = 8; past that, extra clusters start splitting by department instead (see Figure 04).

## 4. Method notes
- **No leakage:** imputation, scaling and PCA are refit inside every cross-validation training fold.
- **Component selection** uses two independent criteria (parallel analysis for structure, the one-standard-error rule for conflict signal) and takes the larger. The variance threshold is reported but not used.
- **Cluster count** is chosen only from internal criteria (GMM BIC with a bootstrap-stability floor). Ground-truth labels are used only afterwards, for validation.

## 5. Limitations
- **Real university benchmarks (`.ectt`).** The 490 scenarios are extracted from 61 real university timetabling files across ITC-2007 (Udine), UniUD, FAU Erlangen, DDS-2008 (Bari), EasyAcademy, and UUMCAS. Conflict outcomes are measured via a deterministic greedy MRV/DSATUR placement pass rather than an exhaustive MILP optimal solver.
- **Unbalanced institution sizes.** Erlangen contains nearly 2,000 curricula whereas smaller benchmarks contain dozens; we cap each suite at 80 curricula for balanced multi-institutional representation.
- **PCA is linear.** Comparing linear Ridge against Random Forest retention verifies how much nonlinear conflict structure is retained, though Kernel PCA or UMAP could also be explored.
- **Moderate silhouette (~0.3–0.4).** Real institutional regimes overlap continuously; archetypes should be read as dense regions of a continuum rather than disjoint classes.
- **Future work:** benchmark MILP and simulated annealing optimality gaps directly across each discovered archetype to automate solver selection.

## Figures
1. Scree plot & parallel analysis
2. Loadings & biplot
3. Conflict-signal preservation (PCA vs PLS)
4. Cluster-count selection & external validation
5. Scenario map
6. Archetype fingerprints
7. Archetypes vs. true scenario types
