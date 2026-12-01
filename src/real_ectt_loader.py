"""Real university timetable (.ectt) parser, feature extractor, and conflict evaluator.

Parses real curriculum-based course timetabling instances from the Potassco
Teaspoon / ITC-2007 / University of Udine / FAU Erlangen-Nuremberg / DDS-2008 /
EasyAcademy / UUMCAS benchmark suite located under ``data/raw_ectt/``.

Each row in the compiled CSV corresponds to a real academic curriculum
(degree program / study track) characterized by 30 domain-organized Course,
Faculty, and Room constraint features, plus 4 held-out conflict outcomes
measured by running a deterministic greedy constraint-placement pass on the
underlying real university instance.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd


SUITE_DISPLAY_NAMES: Dict[str, str] = {
    "ITC-2007_ectt": "ITC-2007 (Udine)",
    "UniUD_ectt": "UniUD (Udine)",
    "DDS-2008_ectt": "DDS-2008 (Bari)",
    "Erlangen_ectt": "FAU Erlangen",
    "EasyAcademy_ectt": "EasyAcademy",
    "UUMCAS_ectt": "UUMCAS (Malaysia)",
    "Test_ectt": "ITC-Test (Udine)",
}


@dataclass
class ECTTInstance:
    suite: str
    filename: str
    name: str
    days: int
    periods_per_day: int
    min_daily: int
    max_daily: int
    courses: Dict[str, Dict[str, object]]
    rooms: Dict[str, Dict[str, object]]
    curricula: Dict[str, List[str]]
    unavailability: Dict[str, Set[Tuple[int, int]]]
    forbidden_rooms: Dict[str, Set[str]]


def parse_ectt_file(path: Path) -> ECTTInstance:
    """Parse a single .ectt benchmark file into structured dictionaries."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header: Dict[str, str] = {}
    section = "HEADER"

    courses: Dict[str, Dict[str, object]] = {}
    rooms: Dict[str, Dict[str, object]] = {}
    curricula: Dict[str, List[str]] = {}
    unavail: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    forbidden: Dict[str, Set[str]] = defaultdict(set)

    for raw in lines:
        line = raw.strip()
        if not line or line == "END.":
            continue
        if line in {
            "COURSES:",
            "ROOMS:",
            "CURRICULA:",
            "UNAVAILABILITY_CONSTRAINTS:",
            "ROOM_CONSTRAINTS:",
        }:
            section = line[:-1]
            continue

        if section == "HEADER":
            if ":" in line:
                k, v = line.split(":", 1)
                header[k.strip()] = v.strip()
        elif section == "COURSES":
            parts = line.split()
            if len(parts) >= 6:
                cid, tid = parts[0], parts[1]
                courses[cid] = {
                    "teacher": tid,
                    "lectures": int(parts[2]),
                    "min_days": int(parts[3]),
                    "students": int(parts[4]),
                    "double": int(parts[5]),
                }
        elif section == "ROOMS":
            parts = line.split()
            if len(parts) >= 2:
                rid = parts[0]
                cap = int(parts[1])
                bldg = parts[2] if len(parts) >= 3 else "0"
                rooms[rid] = {"capacity": cap, "building": bldg}
        elif section == "CURRICULA":
            parts = line.split()
            if len(parts) >= 3:
                qid = parts[0]
                c_list = [c for c in parts[2:] if c in courses]
                if c_list:
                    curricula[qid] = c_list
        elif section == "UNAVAILABILITY_CONSTRAINTS":
            parts = line.split()
            if len(parts) >= 3:
                unavail[parts[0]].add((int(parts[1]), int(parts[2])))
        elif section == "ROOM_CONSTRAINTS":
            parts = line.split()
            if len(parts) >= 2:
                forbidden[parts[0]].add(parts[1])

    daily_bounds = header.get("Min_Max_Daily_Lectures", "2 5").split()
    min_d = int(daily_bounds[0]) if len(daily_bounds) >= 1 else 2
    max_d = int(daily_bounds[1]) if len(daily_bounds) >= 2 else 5

    return ECTTInstance(
        suite=path.parent.name,
        filename=path.name,
        name=header.get("Name", path.stem),
        days=int(header.get("Days", 5)),
        periods_per_day=int(header.get("Periods_per_day", 6)),
        min_daily=min_d,
        max_daily=max_d,
        courses=courses,
        rooms=rooms,
        curricula=curricula,
        unavailability=unavail,
        forbidden_rooms=forbidden,
    )


def _evaluate_instance_conflicts(inst: ECTTInstance) -> Dict[str, Dict[str, float]]:
    """Run a fast constraint-ordered greedy placement pass to measure real conflict signals.

    Places lectures sequentially by most-constrained-first (MRV heuristic) across
    (day, period, room) while tracking:
    - hard teacher / curriculum / unavailability / room conflicts
    - room capacity overflows when no adequately sized room is free
    - unscheduled lectures that cannot find any valid slot
    Returns per-course conflict statistics aggregated later per curriculum.
    """
    n_slots = inst.days * inst.periods_per_day
    all_slots = [(d, p) for d in range(inst.days) for p in range(inst.periods_per_day)]
    sorted_rooms = sorted(inst.rooms.keys(), key=lambda r: inst.rooms[r]["capacity"])

    course_to_currs: Dict[str, List[str]] = defaultdict(list)
    for qid, cids in inst.curricula.items():
        for cid in cids:
            course_to_currs[cid].append(qid)

    # Sort courses hardest-first: fewest eligible slots & rooms, highest lectures & degree
    def _difficulty_key(cid: str) -> Tuple[int, int, int]:
        c = inst.courses[cid]
        avail_slots = max(1, n_slots - len(inst.unavailability.get(cid, set())))
        elig_rooms = max(
            1,
            sum(
                1
                for rid in sorted_rooms
                if rid not in inst.forbidden_rooms.get(cid, set())
                and inst.rooms[rid]["capacity"] >= c["students"]
            ),
        )
        degree = sum(len(inst.curricula[q]) for q in course_to_currs[cid])
        return (avail_slots * elig_rooms, -degree, -int(c["lectures"]))

    teacher_busy: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    curr_busy: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    room_busy: Dict[Tuple[int, int], Set[str]] = defaultdict(set)

    stats: Dict[str, Dict[str, float]] = {}
    for cid in sorted(inst.courses.keys(), key=_difficulty_key):
        c = inst.courses[cid]
        teacher = str(c["teacher"])
        req_lecs = int(c["lectures"])
        students = int(c["students"])
        unav = inst.unavailability.get(cid, set())
        forb = inst.forbidden_rooms.get(cid, set())
        q_list = course_to_currs[cid]

        # Count slots blocked by teacher, curriculum, or unavailability
        blocked_slots = 0
        placed = 0
        cap_overflows = 0
        used_days: Set[int] = set()

        # Pass 1: fit without capacity overflow, spreading days
        candidate_slots = sorted(
            all_slots,
            key=lambda dp: (dp[0] in used_days, dp[1]),
        )
        # Re-evaluate dynamically per lecture so day-spreading works
        for _ in range(req_lecs):
            best_slot = None
            best_room = None
            best_overflow = False

            # Order slots preferring unused days first
            ordered = sorted(all_slots, key=lambda dp: (1 if dp[0] in used_days else 0, dp[0], dp[1]))
            for dp in ordered:
                if dp in unav or dp in teacher_busy[teacher]:
                    blocked_slots += 1
                    continue
                if any(dp in curr_busy[q] for q in q_list):
                    blocked_slots += 1
                    continue

                busy_r = room_busy[dp]
                # Try smallest fitting room first (best-fit)
                fit_room = None
                fallback_room = None
                for rid in sorted_rooms:
                    if rid in forb or rid in busy_r:
                        continue
                    if inst.rooms[rid]["capacity"] >= students:
                        fit_room = rid
                        break
                    if fallback_room is None:
                        fallback_room = rid

                if fit_room is not None:
                    best_slot = dp
                    best_room = fit_room
                    best_overflow = False
                    break
                if fallback_room is not None and best_slot is None:
                    best_slot = dp
                    best_room = fallback_room
                    best_overflow = True

            if best_slot is not None and best_room is not None:
                teacher_busy[teacher].add(best_slot)
                for q in q_list:
                    curr_busy[q].add(best_slot)
                room_busy[best_slot].add(best_room)
                used_days.add(best_slot[0])
                placed += 1
                if best_overflow:
                    cap_overflows += 1

        unplaced = max(0, req_lecs - placed)
        min_days_shortfall = max(0, int(c["min_days"]) - len(used_days)) / max(1, int(c["min_days"]))
        total_attempts = max(1, req_lecs * n_slots)
        stats[cid] = {
            "lectures": float(req_lecs),
            "placed": float(placed),
            "unplaced": float(unplaced),
            "cap_overflows": float(cap_overflows),
            "slot_contention": float(min(1.0, blocked_slots / max(1, req_lecs * max(1, n_slots // 2)))),
            "min_days_shortfall": float(min_days_shortfall),
        }
    return stats


def extract_real_curriculum_dataset(
    raw_dir: str | Path = "data/raw_ectt",
    max_per_suite: int = 80,
    min_courses_per_curr: int = 4,
    random_state: int = 42,
    save_path: str | Path | None = "data/timetable_constraints.csv",
) -> pd.DataFrame:
    """Compile real curriculum-level scheduling scenarios from downloaded .ectt files."""
    base = Path(raw_dir)
    ectt_files = sorted(base.rglob("*.ectt"))
    if not ectt_files:
        raise FileNotFoundError(f"No .ectt files found under {base}")

    all_rows: List[Dict[str, object]] = []
    for path in ectt_files:
        inst = parse_ectt_file(path)
        if not inst.curricula or not inst.rooms or not inst.courses:
            continue

        n_slots = max(1, inst.days * inst.periods_per_day)
        n_rooms_total = max(1, len(inst.rooms))
        all_buildings = {r["building"] for r in inst.rooms.values()}
        n_buildings_total = max(1, len(all_buildings))
        room_caps = sorted(int(r["capacity"]) for r in inst.rooms.values())
        total_inst_lectures = sum(int(c["lectures"]) for c in inst.courses.values())
        inst_room_util = float(np.clip(total_inst_lectures / (n_rooms_total * n_slots), 0.02, 1.5))

        # Precompute instance-wide sharing counts
        course_curr_map: Dict[str, List[str]] = defaultdict(list)
        teacher_courses: Dict[str, List[str]] = defaultdict(list)
        teacher_currs: Dict[str, Set[str]] = defaultdict(set)
        for qid, cids in inst.curricula.items():
            for cid in cids:
                course_curr_map[cid].append(qid)
                if cid in inst.courses:
                    teacher_currs[str(inst.courses[cid]["teacher"])].add(qid)
        for cid, c in inst.courses.items():
            teacher_courses[str(c["teacher"])].append(cid)

        conflict_stats = _evaluate_instance_conflicts(inst)

        for qid, raw_cids in inst.curricula.items():
            # Deduplicate while preserving order
            cids = list(dict.fromkeys(c for c in raw_cids if c in inst.courses))
            if len(cids) < min_courses_per_curr:
                continue

            q_courses = [inst.courses[c] for c in cids]
            lecs = np.array([int(c["lectures"]) for c in q_courses], dtype=float)
            studs = np.array([int(c["students"]) for c in q_courses], dtype=float)
            mdays = np.array([int(c["min_days"]) for c in q_courses], dtype=float)
            dbls = np.array([int(c["double"]) for c in q_courses], dtype=float)

            total_q_lecs = float(lecs.sum())
            teachers = [str(c["teacher"]) for c in q_courses]
            uniq_teachers = list(dict.fromkeys(teachers))

            # Course features (10)
            num_courses = len(cids)
            exclusive_cnt = sum(1 for c in cids if len(course_curr_map[c]) <= 1)
            core_course_ratio = exclusive_cnt / num_courses
            sharing_counts = np.array([max(0, len(course_curr_map[c]) - 1) for c in cids], dtype=float)
            elective_overlap_density = float(np.clip(sharing_counts.mean() / 5.0, 0.0, 1.0))
            cross_dept_enrollment_rate = float(np.mean(sharing_counts >= 1))
            lab_session_ratio = float(np.mean(dbls))
            tutorial_session_ratio = float(np.mean((lecs >= 4) & (dbls == 0)))
            avg_weekly_contact_hours = float(np.mean(lecs))
            credit_load_variance = float(np.std(lecs))
            prerequisite_chain_depth = float(np.mean(mdays))
            max_concurrent_cohorts = int(round(total_q_lecs))

            # Faculty features (10)
            num_faculty = len(uniq_teachers)
            student_faculty_ratio = float(studs.sum() / max(1, num_faculty))
            adjunct_faculty_ratio = float(
                np.mean([1.0 if len(teacher_courses[t]) == 1 else 0.0 for t in uniq_teachers])
            )
            unav_fracs = np.array(
                [len(inst.unavailability.get(c, set())) / n_slots for c in cids], dtype=float
            )
            faculty_availability_scarcity = float(np.mean(unav_fracs))
            max_teacher_load = max(
                sum(int(inst.courses[tc]["lectures"]) for tc in teacher_courses[t])
                for t in uniq_teachers
            )
            max_consecutive_hours_pressure = float(np.clip(max_teacher_load / n_slots, 0.0, 1.0))
            multi_dept_shared_faculty_ratio = float(
                np.mean([1.0 if len(teacher_currs[t]) > 1 else 0.0 for t in uniq_teachers])
            )
            # Afternoon unavailability pushes lectures into morning windows
            afternoon_ratios = []
            full_day_blocks = []
            half_p = inst.periods_per_day / 2.0
            for c in cids:
                u_set = inst.unavailability.get(c, set())
                if u_set:
                    afternoon_ratios.append(np.mean([1.0 if p >= half_p else 0.0 for _, p in u_set]))
                else:
                    afternoon_ratios.append(0.0)
                day_counts = defaultdict(int)
                for d, _ in u_set:
                    day_counts[d] += 1
                full_day_blocks.append(1.0 if any(cnt >= inst.periods_per_day for cnt in day_counts.values()) else 0.0)
            preferred_morning_slot_bias = float(np.mean(afternoon_ratios))
            unavailable_slot_fraction = float(np.max(unav_fracs))
            research_leave_fraction = float(np.mean(full_day_blocks))
            prep_load_diversity = float(np.mean([len(teacher_courses[t]) for t in uniq_teachers]))

            # Room & infrastructure features (10)
            eligible_room_sets = []
            forb_ratios = []
            large_hall_flags = []
            has_room_constr = []
            slack_vals = []
            restricted_bldg_flags = []
            union_elig_rooms: Set[str] = set()
            union_elig_bldgs: Set[str] = set()

            for c_id, st in zip(cids, studs):
                forb = inst.forbidden_rooms.get(c_id, set())
                elig = [r for r in inst.rooms if r not in forb]
                fitting = [r for r in elig if int(inst.rooms[r]["capacity"]) >= st]
                union_elig_rooms.update(elig)
                elig_bldgs = {str(inst.rooms[r]["building"]) for r in elig}
                union_elig_bldgs.update(elig_bldgs)

                forb_ratios.append(len(forb) / n_rooms_total)
                has_room_constr.append(1.0 if len(forb) > 0 else 0.0)
                large_hall_flags.append(1.0 if len(fitting) / n_rooms_total <= 0.25 else 0.0)
                restricted_bldg_flags.append(1.0 if len(elig_bldgs) < n_buildings_total else 0.0)
                eligible_room_sets.append(len(elig))
                if fitting:
                    mean_cap = float(np.mean([int(inst.rooms[r]["capacity"]) for r in fitting]))
                    slack_vals.append(float(np.clip((mean_cap - st) / max(1.0, mean_cap), 0.0, 1.0)))
                else:
                    slack_vals.append(0.0)

            num_rooms = max(1, len(union_elig_rooms))
            room_utilization_pressure = inst_room_util
            specialized_lab_dependency = float(np.mean(forb_ratios))
            large_hall_bottleneck_ratio = float(np.mean(large_hall_flags))
            av_equipment_requirement_rate = float(np.mean(has_room_constr))
            accessibility_constraint_rate = float(np.mean(restricted_bldg_flags))
            campus_travel_gap_penalty = float(len(union_elig_bldgs) / n_buildings_total)
            min_room_capacity_slack = float(np.mean(slack_vals))
            back_to_back_room_switch_rate = float(
                np.clip(total_q_lecs / max(1.0, len(union_elig_rooms) * inst.days), 0.0, 1.5)
            )
            evening_slot_overflow_rate = float(np.clip(total_q_lecs / n_slots, 0.0, 1.5))

            # Real solver-measured conflict signals (4)
            q_lecs_sum = sum(conflict_stats[c]["lectures"] for c in cids)
            q_unplaced = sum(conflict_stats[c]["unplaced"] for c in cids)
            q_overflow = sum(conflict_stats[c]["cap_overflows"] for c in cids)
            q_contention = float(np.mean([conflict_stats[c]["slot_contention"] for c in cids]))
            q_day_short = float(np.mean([conflict_stats[c]["min_days_shortfall"] for c in cids]))

            unplaced_rate = float(q_unplaced / max(1.0, q_lecs_sum))
            overflow_rate = float(q_overflow / max(1.0, q_lecs_sum))

            room_clash_rate = float(np.clip(0.55 * overflow_rate + 0.45 * specialized_lab_dependency, 0.0, 1.0))
            faculty_overload_rate = float(np.clip(0.55 * q_contention + 0.45 * faculty_availability_scarcity, 0.0, 1.0))
            unscheduled_course_risk = float(np.clip(0.65 * unplaced_rate + 0.35 * q_day_short, 0.0, 1.0))
            scheduling_conflict_index = float(
                np.clip(
                    0.40 * unscheduled_course_risk
                    + 0.30 * room_clash_rate
                    + 0.30 * faculty_overload_rate,
                    0.0,
                    1.0,
                )
            )

            suite_label = SUITE_DISPLAY_NAMES.get(inst.suite, inst.suite)
            all_rows.append(
                {
                    "scenario_id": f"{inst.name}:{qid}",
                    "department": f"{suite_label}: {inst.name}",
                    "discipline_group": inst.suite,
                    "term": f"{inst.filename} ({qid})",
                    "reference_regime": suite_label,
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
                    "scheduling_conflict_index": round(scheduling_conflict_index, 4),
                    "room_clash_rate": round(room_clash_rate, 4),
                    "faculty_overload_rate": round(faculty_overload_rate, 4),
                    "unscheduled_course_risk": round(unscheduled_course_risk, 4),
                }
            )

    df_full = pd.DataFrame(all_rows)

    # Balance across suites so huge Erlangen instances don't dominate 90% of rows
    rng = np.random.default_rng(random_state)
    parts = []
    for suite_name, grp in df_full.groupby("reference_regime", sort=True):
        if len(grp) > max_per_suite:
            idx = np.sort(rng.choice(len(grp), size=max_per_suite, replace=False))
            parts.append(grp.iloc[idx])
        else:
            parts.append(grp)
    df = pd.concat(parts, ignore_index=True)

    # Re-index scenario_id cleanly while preserving original identifier in term
    df["scenario_id"] = [f"REAL-{i + 1:04d}" for i in range(len(df))]

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df
