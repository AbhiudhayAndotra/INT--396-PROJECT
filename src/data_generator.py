"""Multi-disciplinary timetable constraint dataset compiler and generator.

Compiles a high-dimensional feature matrix spanning three constraint domains
(course, faculty, and room/infrastructure) across academic departments and
scheduling terms, alongside held-out scheduling-conflict ground-truth metrics
used to validate conflict-signal preservation after PCA reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


COURSE_FEATURES: List[str] = [
    "num_courses",
    "core_course_ratio",
    "elective_overlap_density",
    "cross_dept_enrollment_rate",
    "lab_session_ratio",
    "tutorial_session_ratio",
    "avg_weekly_contact_hours",
    "credit_load_variance",
    "prerequisite_chain_depth",
    "max_concurrent_cohorts",
]

FACULTY_FEATURES: List[str] = [
    "num_faculty",
    "student_faculty_ratio",
    "adjunct_faculty_ratio",
    "faculty_availability_scarcity",
    "max_consecutive_hours_pressure",
    "multi_dept_shared_faculty_ratio",
    "preferred_morning_slot_bias",
    "unavailable_slot_fraction",
    "research_leave_fraction",
    "prep_load_diversity",
]

ROOM_FEATURES: List[str] = [
    "num_rooms",
    "room_utilization_pressure",
    "specialized_lab_dependency",
    "large_hall_bottleneck_ratio",
    "av_equipment_requirement_rate",
    "accessibility_constraint_rate",
    "campus_travel_gap_penalty",
    "min_room_capacity_slack",
    "back_to_back_room_switch_rate",
    "evening_slot_overflow_rate",
]

ALL_CONSTRAINT_FEATURES: List[str] = (
    COURSE_FEATURES + FACULTY_FEATURES + ROOM_FEATURES
)

CONFLICT_TARGETS: List[str] = [
    "scheduling_conflict_index",
    "room_clash_rate",
    "faculty_overload_rate",
    "unscheduled_course_risk",
]


@dataclass(frozen=True)
class DepartmentProfile:
    """Baseline structural profile for an academic department."""

    name: str
    discipline_group: str
    base_courses: float
    lab_intensity: float
    cross_dept_coupling: float
    large_lecture_share: float
    faculty_scarcity: float
    room_scarcity: float
    time_window_rigidity: float


DEPARTMENT_PROFILES: Tuple[DepartmentProfile, ...] = (
    DepartmentProfile("Computer Science", "Engineering & Computing", 48, 0.58, 0.45, 0.52, 0.50, 0.62, 0.42),
    DepartmentProfile("Electrical Engineering", "Engineering & Computing", 42, 0.68, 0.35, 0.40, 0.48, 0.66, 0.48),
    DepartmentProfile("Mechanical Engineering", "Engineering & Computing", 40, 0.72, 0.28, 0.36, 0.44, 0.70, 0.52),
    DepartmentProfile("Mathematics", "Natural & Formal Sciences", 46, 0.14, 0.76, 0.58, 0.38, 0.42, 0.46),
    DepartmentProfile("Physics", "Natural & Formal Sciences", 34, 0.64, 0.48, 0.34, 0.42, 0.58, 0.44),
    DepartmentProfile("Chemistry & Biology", "Natural & Formal Sciences", 38, 0.78, 0.42, 0.32, 0.46, 0.74, 0.55),
    DepartmentProfile("Business & Economics", "Professional & Social", 52, 0.16, 0.52, 0.68, 0.56, 0.54, 0.60),
    DepartmentProfile("Humanities & Arts", "Humanities & Design", 44, 0.22, 0.64, 0.22, 0.54, 0.36, 0.58),
    DepartmentProfile("Architecture & Design", "Humanities & Design", 30, 0.82, 0.20, 0.18, 0.52, 0.68, 0.62),
    DepartmentProfile("Data & Cognitive Science", "Interdisciplinary", 36, 0.50, 0.80, 0.46, 0.58, 0.56, 0.45),
)


# Scenario archetypes modulate baseline departmental features to represent
# distinct operational regimes across semesters, campuses, and policies.
SCENARIO_MODIFIERS: Dict[str, Dict[str, float]] = {
    "Balanced Standard Term": {
        "scale": 1.00,
        "lab_shift": 0.00,
        "coupling_shift": 0.00,
        "faculty_pressure": 0.00,
        "room_pressure": 0.00,
        "rigidity_shift": 0.00,
    },
    "Lab-Intensive Bottleneck": {
        "scale": 1.05,
        "lab_shift": 0.24,
        "coupling_shift": -0.05,
        "faculty_pressure": 0.08,
        "room_pressure": 0.26,
        "rigidity_shift": 0.10,
    },
    "Cross-Disciplinary Elective Surge": {
        "scale": 1.15,
        "lab_shift": -0.06,
        "coupling_shift": 0.28,
        "faculty_pressure": 0.14,
        "room_pressure": 0.12,
        "rigidity_shift": 0.05,
    },
    "Faculty-Constrained Peak": {
        "scale": 1.08,
        "lab_shift": 0.04,
        "coupling_shift": 0.10,
        "faculty_pressure": 0.30,
        "room_pressure": 0.10,
        "rigidity_shift": 0.24,
    },
    "High-Enrollment Lecture Crunch": {
        "scale": 1.28,
        "lab_shift": -0.14,
        "coupling_shift": 0.16,
        "faculty_pressure": 0.18,
        "room_pressure": 0.28,
        "rigidity_shift": 0.14,
    },
}


def _clip01(values: np.ndarray | float) -> np.ndarray | float:
    return np.clip(values, 0.02, 0.98)


def generate_timetable_constraints(
    n_scenarios: int = 250,
    random_state: int = 42,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a multi-disciplinary dataset of timetable constraint scenarios.

    Each row represents a department-term scheduling scenario characterized by
    30 correlated constraint features across course, faculty, and room domains,
    plus ground-truth scheduling-conflict targets derived from underlying latent
    resource bottlenecks and cross-domain interactions.

    Parameters
    ----------
    n_scenarios:
        Total number of scheduling scenarios to synthesize.
    random_state:
        Seed for deterministic generation.
    save_path:
        Optional CSV output path to persist the compiled dataset.

    Returns
    -------
    pd.DataFrame
        Compiled dataframe with metadata, 30 constraint features, and 4 conflict
        signal targets.
    """
    rng = np.random.default_rng(random_state)
    regime_names = list(SCENARIO_MODIFIERS.keys())

    records: List[Dict[str, object]] = []
    for idx in range(n_scenarios):
        dept = DEPARTMENT_PROFILES[idx % len(DEPARTMENT_PROFILES)]
        # Assign regime with slight department affinity plus random exploration
        if rng.random() < 0.65:
            if dept.lab_intensity > 0.65:
                regime = "Lab-Intensive Bottleneck"
            elif dept.cross_dept_coupling > 0.60:
                regime = "Cross-Disciplinary Elective Surge"
            elif dept.faculty_scarcity > 0.53:
                regime = "Faculty-Constrained Peak"
            elif dept.large_lecture_share > 0.55:
                regime = "High-Enrollment Lecture Crunch"
            else:
                regime = "Balanced Standard Term"
        else:
            regime = regime_names[int(rng.integers(0, len(regime_names)))]

        mod = SCENARIO_MODIFIERS[regime]

        # Latent structural factors (drive realistic multi-feature collinearity)
        scale_factor = mod["scale"] * rng.normal(1.0, 0.08)
        lab_factor = float(_clip01(dept.lab_intensity + mod["lab_shift"] + rng.normal(0.0, 0.06)))
        coupling_factor = float(_clip01(dept.cross_dept_coupling + mod["coupling_shift"] + rng.normal(0.0, 0.06)))
        faculty_factor = float(_clip01(dept.faculty_scarcity + mod["faculty_pressure"] + rng.normal(0.0, 0.06)))
        room_factor = float(_clip01(dept.room_scarcity + mod["room_pressure"] + rng.normal(0.0, 0.06)))
        rigidity_factor = float(_clip01(dept.time_window_rigidity + mod["rigidity_shift"] + rng.normal(0.0, 0.06)))
        lecture_factor = float(_clip01(dept.large_lecture_share + 0.15 * (mod["scale"] - 1.0) + rng.normal(0.0, 0.06)))

        # --- Course constraint features (10) ---
        num_courses = int(np.clip(round(dept.base_courses * scale_factor + rng.normal(0, 2.5)), 18, 85))
        core_course_ratio = float(_clip01(0.55 + 0.25 * (1.0 - coupling_factor) + rng.normal(0, 0.05)))
        elective_overlap_density = float(_clip01(0.18 + 0.68 * coupling_factor + 0.10 * (scale_factor - 1.0) + rng.normal(0, 0.04)))
        cross_dept_enrollment_rate = float(_clip01(0.10 + 0.72 * coupling_factor + rng.normal(0, 0.04)))
        lab_session_ratio = float(_clip01(lab_factor + rng.normal(0, 0.03)))
        tutorial_session_ratio = float(_clip01(0.22 + 0.38 * lecture_factor - 0.10 * lab_factor + rng.normal(0, 0.04)))
        avg_weekly_contact_hours = float(np.clip(3.2 + 2.4 * lab_factor + 0.8 * core_course_ratio + rng.normal(0, 0.25), 2.5, 7.5))
        credit_load_variance = float(np.clip(0.35 + 0.90 * lab_factor + 0.45 * coupling_factor + rng.normal(0, 0.12), 0.15, 2.2))
        prerequisite_chain_depth = float(np.clip(2.0 + 3.5 * core_course_ratio + 1.2 * lab_factor + rng.normal(0, 0.4), 1.0, 7.5))
        max_concurrent_cohorts = int(np.clip(round(3 + 8 * scale_factor * lecture_factor + rng.normal(0, 0.9)), 2, 18))

        # --- Faculty constraint features (10) ---
        num_faculty = int(np.clip(round(num_courses / (2.0 + 1.1 * faculty_factor) + rng.normal(0, 1.5)), 8, 45))
        student_faculty_ratio = float(np.clip(12.0 + 22.0 * lecture_factor + 14.0 * faculty_factor + rng.normal(0, 1.8), 8.0, 58.0))
        adjunct_faculty_ratio = float(_clip01(0.12 + 0.50 * faculty_factor + 0.14 * coupling_factor + rng.normal(0, 0.05)))
        faculty_availability_scarcity = float(_clip01(0.18 + 0.65 * faculty_factor + 0.18 * rigidity_factor + rng.normal(0, 0.04)))
        max_consecutive_hours_pressure = float(_clip01(0.20 + 0.55 * faculty_factor + 0.20 * lab_factor + rng.normal(0, 0.05)))
        multi_dept_shared_faculty_ratio = float(_clip01(0.08 + 0.62 * coupling_factor + 0.18 * faculty_factor + rng.normal(0, 0.04)))
        preferred_morning_slot_bias = float(_clip01(0.30 + 0.55 * rigidity_factor + rng.normal(0, 0.05)))
        unavailable_slot_fraction = float(_clip01(0.12 + 0.58 * faculty_factor + 0.22 * adjunct_faculty_ratio + rng.normal(0, 0.04)))
        research_leave_fraction = float(_clip01(0.05 + 0.35 * faculty_factor - 0.12 * adjunct_faculty_ratio + rng.normal(0, 0.03)))
        prep_load_diversity = float(np.clip(1.4 + 2.2 * coupling_factor + 1.5 * faculty_factor + rng.normal(0, 0.25), 1.0, 5.5))

        # --- Room & infrastructure constraint features (10) ---
        num_rooms = int(np.clip(round(num_courses / (2.8 + 1.6 * room_factor) + rng.normal(0, 1.2)), 5, 32))
        room_utilization_pressure = float(_clip01(0.28 + 0.55 * room_factor + 0.22 * (scale_factor - 0.85) + rng.normal(0, 0.04)))
        specialized_lab_dependency = float(_clip01(0.10 + 0.78 * lab_factor + 0.12 * room_factor + rng.normal(0, 0.04)))
        large_hall_bottleneck_ratio = float(_clip01(0.10 + 0.65 * lecture_factor + 0.25 * room_factor + rng.normal(0, 0.04)))
        av_equipment_requirement_rate = float(_clip01(0.25 + 0.45 * lecture_factor + 0.25 * lab_factor + rng.normal(0, 0.05)))
        accessibility_constraint_rate = float(_clip01(0.15 + 0.35 * lecture_factor + 0.20 * rigidity_factor + rng.normal(0, 0.05)))
        campus_travel_gap_penalty = float(_clip01(0.10 + 0.55 * coupling_factor + 0.25 * room_factor + rng.normal(0, 0.05)))
        min_room_capacity_slack = float(_clip01(0.75 - 0.55 * room_factor - 0.20 * lecture_factor + rng.normal(0, 0.05)))
        back_to_back_room_switch_rate = float(_clip01(0.15 + 0.50 * room_factor + 0.25 * coupling_factor + rng.normal(0, 0.04)))
        evening_slot_overflow_rate = float(_clip01(0.08 + 0.48 * room_factor + 0.32 * rigidity_factor + rng.normal(0, 0.04)))

        # --- Ground-truth scheduling-conflict signals (held out from PCA input) ---
        room_clash_rate = float(_clip01(
            0.05
            + 0.34 * room_utilization_pressure
            + 0.26 * specialized_lab_dependency
            + 0.22 * large_hall_bottleneck_ratio
            + 0.14 * (1.0 - min_room_capacity_slack)
            + rng.normal(0, 0.025)
        ))
        faculty_overload_rate = float(_clip01(
            0.04
            + 0.35 * faculty_availability_scarcity
            + 0.25 * unavailable_slot_fraction
            + 0.22 * multi_dept_shared_faculty_ratio
            + 0.16 * preferred_morning_slot_bias
            + rng.normal(0, 0.025)
        ))
        student_clash_component = float(_clip01(
            0.05
            + 0.38 * elective_overlap_density
            + 0.28 * cross_dept_enrollment_rate
            + 0.20 * (max_concurrent_cohorts / 18.0)
            + rng.normal(0, 0.025)
        ))
        scheduling_conflict_index = float(_clip01(
            0.36 * room_clash_rate
            + 0.34 * faculty_overload_rate
            + 0.30 * student_clash_component
            + 0.12 * (room_utilization_pressure * faculty_availability_scarcity)
            + rng.normal(0, 0.018)
        ))
        unscheduled_course_risk = float(_clip01(
            0.55 * scheduling_conflict_index
            + 0.25 * evening_slot_overflow_rate
            + 0.20 * back_to_back_room_switch_rate
            + rng.normal(0, 0.02)
        ))

        term = f"{'Fall' if idx % 2 == 0 else 'Spring'}-{(idx // 20) + 1}"
        records.append(
            {
                "scenario_id": f"SCN-{idx + 1:03d}",
                "department": dept.name,
                "discipline_group": dept.discipline_group,
                "term": term,
                "reference_regime": regime,
                # Course
                "num_courses": num_courses,
                "core_course_ratio": round(core_course_ratio, 4),
                "elective_overlap_density": round(elective_overlap_density, 4),
                "cross_dept_enrollment_rate": round(cross_dept_enrollment_rate, 4),
                "lab_session_ratio": round(lab_session_ratio, 4),
                "tutorial_session_ratio": round(tutorial_session_ratio, 4),
                "avg_weekly_contact_hours": round(avg_weekly_contact_hours, 4),
                "credit_load_variance": round(credit_load_variance, 4),
                "prerequisite_chain_depth": round(prerequisite_chain_depth, 4),
                "max_concurrent_cohorts": max_concurrent_cohorts,
                # Faculty
                "num_faculty": num_faculty,
                "student_faculty_ratio": round(student_faculty_ratio, 4),
                "adjunct_faculty_ratio": round(adjunct_faculty_ratio, 4),
                "faculty_availability_scarcity": round(faculty_availability_scarcity, 4),
                "max_consecutive_hours_pressure": round(max_consecutive_hours_pressure, 4),
                "multi_dept_shared_faculty_ratio": round(multi_dept_shared_faculty_ratio, 4),
                "preferred_morning_slot_bias": round(preferred_morning_slot_bias, 4),
                "unavailable_slot_fraction": round(unavailable_slot_fraction, 4),
                "research_leave_fraction": round(research_leave_fraction, 4),
                "prep_load_diversity": round(prep_load_diversity, 4),
                # Room
                "num_rooms": num_rooms,
                "room_utilization_pressure": round(room_utilization_pressure, 4),
                "specialized_lab_dependency": round(specialized_lab_dependency, 4),
                "large_hall_bottleneck_ratio": round(large_hall_bottleneck_ratio, 4),
                "av_equipment_requirement_rate": round(av_equipment_requirement_rate, 4),
                "accessibility_constraint_rate": round(accessibility_constraint_rate, 4),
                "campus_travel_gap_penalty": round(campus_travel_gap_penalty, 4),
                "min_room_capacity_slack": round(min_room_capacity_slack, 4),
                "back_to_back_room_switch_rate": round(back_to_back_room_switch_rate, 4),
                "evening_slot_overflow_rate": round(evening_slot_overflow_rate, 4),
                # Conflict signals
                "scheduling_conflict_index": round(scheduling_conflict_index, 4),
                "room_clash_rate": round(room_clash_rate, 4),
                "faculty_overload_rate": round(faculty_overload_rate, 4),
                "unscheduled_course_risk": round(unscheduled_course_risk, 4),
            }
        )

    df = pd.DataFrame(records)
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df


def load_or_generate_dataset(
    input_path: str | Path | None = None,
    n_scenarios: int = 250,
    random_state: int = 42,
    save_generated_path: str | Path | None = None,
    use_synthetic: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load an existing/real constraint CSV, extract real .ectt files, or synthesize."""
    target_path = Path(input_path) if input_path is not None else (
        Path(save_generated_path) if (save_generated_path is not None and not use_synthetic) else None
    )

    if target_path is not None and target_path.exists() and (input_path is not None or not use_synthetic):
        df = pd.read_csv(target_path)
        missing = [c for c in ALL_CONSTRAINT_FEATURES if c not in df.columns]
        if missing:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in numeric_cols if c not in CONFLICT_TARGETS]
            if not feature_cols:
                raise ValueError(
                    f"Input dataset lacks expected constraint features ({missing}) "
                    "and has no usable numeric feature columns."
                )
            return df, feature_cols
        return df, list(ALL_CONSTRAINT_FEATURES)

    raw_ectt_dir = Path(__file__).resolve().parent.parent / "data" / "raw_ectt"
    if input_path is None and not use_synthetic and raw_ectt_dir.exists() and any(raw_ectt_dir.rglob("*.ectt")):
        from src.real_ectt_loader import extract_real_curriculum_dataset

        df = extract_real_curriculum_dataset(
            raw_dir=raw_ectt_dir,
            random_state=random_state,
            save_path=save_generated_path,
        )
        return df, list(ALL_CONSTRAINT_FEATURES)

    df = generate_timetable_constraints(
        n_scenarios=n_scenarios,
        random_state=random_state,
        save_path=save_generated_path,
    )
    return df, list(ALL_CONSTRAINT_FEATURES)
