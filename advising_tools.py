"""Benchmark answer fields and supported operations. All arithmetic runs locally."""

import re
from collections import Counter
from datetime import date
from itertools import groupby
from math import ceil, floor
from statistics import mean

from academics import WEIGHTS, alert, attendance

# More specific requests precede their component metrics.
PATTERNS = {
    "attendance_change": r"alert color change.*|classification.*shift",
    "exam_minus_quiz": r"difference between exam average and quiz average",
    "exclude_weakest": r"worst.performing component|weakest assessment component",
    "next_letter": r"next letter grade",
    "attendance_difference": r"difference between weighted and unweighted",
    "project_minus_grade": r"project average compared to",
    "submission_delay": r"average submission delay",
    "passing_margin": r"grade points above or below passing",
    "absence_streak": r"consecutive absences",
    "weeks_behind": r"weeks behind schedule",
    "module_gap": r"modules ahead or behind",
    "extra_sessions": r"additional lecture sessions",
    "attendance_gap": r"escape the red alert attendance threshold",
    "green_grade_gap": r"green alert grade threshold",
    "required_assignment": r"minimum assignment average",
    "required_exam": r"minimum exam (score|average)",
    "top_grade_attendance": r"weighted attendance of the highest.grade student",
    "lowest_attendance_grade": r"grade of the student with the lowest weighted attendance",
    "highest_compliant_grade": r"highest grade.*attendance requirement",
    "mentor_max_red": r"mentor with the most red.alert",
    "red_mean_grade": r"average grade of red.alert students",
    "failing_attendance": r"average weighted attendance of failing students",
    "failing_deficit": r"average grade deficit",
    "green_pct": r"percentage of students.*green alert status",
    "risk_pct": r"percentage of students.*at risk.*progress status",
    "passing_pct": r"percentage of students.*currently passing",
    "low_attendance_count": r"how many students.*attendance below",
    "grade_count": r"how many students.*grade of .* or above",
    "red_count": r"how many (students.*red alert status|red.alert students)",
    "group_grade": r"average grade of (all students|students mentored|batch-)",
    "group_completion": r"average course completion",
    "group_attendance": r"average weighted attendance of students",
    "group_count": r"how many students are in",
    "attendance_check": r"minimum attendance requirement",
    "call_priority": r"parent call priority",
    "alert": r"alert color",
    "letter": r"letter grade",
    "pass": r"passed their course",
    "progress": r"progress status",
    "completion": r"course completion percentage",
    "module": r"current module|which module number",
    "assessment_count": r"how many assessments|count the total number of assessment",
    "session_count": r"how many attendance records",
    "lab_attendance": r"lab session attendance percentage",
    "simple_attendance": r"unweighted.*attendance percentage",
    "attendance": r"weighted attendance percentage",
    "component": r"(quiz|assignment|project|exam) average",
    "grade": r"overall grade",
    "course_modules": r"how many total modules",
    "course_pass": r"what is the passing grade",
}
UNAVAILABLE = re.compile(
    r"survey|12th standard|emergency contact|internship|occupation|peer review|cgpa|hostel|job applications|linkedin|log in|mental health|siblings|laptop|body mass index|campus events|discipline record|clubs|prizes|screen time|library|sleep schedule|typing speed|social network",
    re.IGNORECASE,
)


class Unsupported(ValueError):
    """The engine cannot resolve this request with its implemented tools."""


def answer(lookup, rule=0, final=None):
    if final is None:
        final = lookup
    return {
        "answerable": 1,
        "lookup_value": round(float(lookup), 4),
        "rule_value": round(float(rule), 4),
        "final_answer": round(float(final), 4),
    }


def out_of_scope():
    return {"answerable": 0, "lookup_value": -1, "rule_value": -1, "final_answer": -1}


def operation(query):
    if UNAVAILABLE.search(query):
        return "out_of_scope"
    if re.search(
        r"\b(last month|this month|monthly|yesterday|last week)\b", query, re.IGNORECASE
    ):
        raise Unsupported("Date-filtered calculations are not supported")
    for name, pattern in PATTERNS.items():
        if re.search(pattern, query, re.IGNORECASE):
            return name
    raise Unsupported("No matching question type")


def single_value(name, s, q):
    g, current = s.grade, s.current
    passing = float(s.course["passing_grade"])
    if name == "grade":
        return answer(g)
    if name == "module":
        return answer(current)
    if name == "assessment_count":
        return answer(len(s.marks))
    if name == "session_count":
        return answer(len(s.sessions))
    if name == "completion":
        return answer(s.completion)
    if name == "component":
        match = re.search(r"(quiz|assignment|project|exam) average", q)
        if not match:
            raise Unsupported("Specify an assessment component")
        return answer(s.averages[match[1]])
    if name == "pass":
        return answer(g, passing, s.passed)
    if name == "passing_margin":
        return answer(g, passing, g - passing)
    if name == "letter":
        return answer(g, 0, 1 + sum(g >= t for t in (50, 60, 70, 80, 90)))
    if name == "progress":
        return answer(current, s.expected, s.progress)
    if name == "weeks_behind":
        return answer(max(0, s.expected - current), 3, 3 * max(0, s.expected - current))
    if name == "module_gap":
        expected = floor(s.expected) if "floor" in q else s.expected
        return answer(current, expected, current - expected)
    if name == "exam_minus_quiz":
        a, b = s.averages["exam"], s.averages["quiz"]
        return answer(a, b, a - b)
    if name == "project_minus_grade":
        a = s.averages["project"]
        return answer(a, g, a - g)
    if name == "exclude_weakest":
        k = min(s.averages, key=s.averages.get)
        return answer(
            g, s.averages[k], (g - s.averages[k] * WEIGHTS[k]) / (1 - WEIGHTS[k])
        )
    if name == "next_letter":
        target = next((t for t in (50, 60, 70, 80, 90) if t > g), 90)
        return answer(g, target, max(0, target - g))
    if name == "submission_delay":
        delays = [
            (
                date.fromisoformat(r["submitted_date"])
                - date.fromisoformat(r["due_date"])
            ).days
            for r in s.marks
            if r["submitted_date"]
        ]
        if not delays:
            raise Unsupported("No submitted assessments")
        return answer(mean(delays))
    if name == "green_grade_gap":
        return answer(g, 75, max(0, 75 - g))
    if name in ("required_assignment", "required_exam"):
        component = "exam" if name == "required_exam" else "assignment"
        target = (
            90
            if "a+" in q
            else 70
            if "b grade" in q or "grade of 70" in q or "for b grade" in q
            else passing
        )
        base = g - WEIGHTS[component] * s.averages[component]
        return answer(
            base, target, min(100, max(0, (target - base) / WEIGHTS[component]))
        )
    if name == "absence_streak":
        ordered = sorted(s.sessions, key=lambda r: r["date"])
        longest = max(
            (
                sum(1 for _ in run)
                for absent, run in groupby(
                    ordered, key=lambda r: r["status"] == "absent"
                )
                if absent
            ),
            default=0,
        )
        return answer(longest, 3, longest >= 3)
    if name == "lab_attendance":
        return answer(attendance([r for r in s.sessions if r["session_type"] == "lab"]))
    if name == "simple_attendance":
        return answer(attendance(s.sessions, False))
    a = attendance(s.sessions)
    if name == "attendance":
        return answer(a)
    if name == "attendance_check":
        return answer(a, 75, a >= 75)
    if name == "attendance_gap":
        return answer(a, 60, max(0, 60 - a))
    if name == "call_priority":
        return answer(alert(g, a))
    if name == "alert":
        return answer(g, a, alert(g, a))
    if name == "attendance_change":
        shift = re.search(r"grade (?:increased by|is boosted by) (\d+(?:\.\d+)?)", q)
        target = re.search(r"exactly (\d+(?:\.\d+)?)%", q)
        if shift:
            changed = alert(g + float(shift[1]), a)
        elif target:
            changed = alert(g, float(target[1]))
        else:
            raise Unsupported("Missing hypothetical change")
        return answer(g, a, alert(g, a) != changed)
    if name == "attendance_difference":
        unweighted = attendance(s.sessions, False)
        return answer(a, unweighted, a - unweighted)
    if name == "extra_sessions":
        n = sum(1.5 if r["session_type"] == "lab" else 1 for r in s.sessions)
        return answer(a, 75, max(0, ceil(n * (75 - a) / 25 - 1e-10)))
    raise Unsupported("Operation requires a group or course")


def calculate(records, name, query):
    q = query.casefold()
    if name == "out_of_scope":
        return out_of_scope()
    if name not in PATTERNS:
        raise Unsupported("Unknown calculation")
    ids = set(re.findall(r"\bstu\d+\b", q))
    if ids:
        if len(ids) != 1:
            raise Unsupported("Expected one student ID")
        student = records.students.get(ids.pop().upper())
        if student is None:
            raise Unsupported("Unknown student ID")
        return single_value(name, student, q)
    course = next(
        (
            r
            for r in records.courses.values()
            if r["course_name"].casefold() in q or r["course_id"].lower() in q
        ),
        None,
    )
    if name in ("course_modules", "course_pass"):
        if not course:
            raise Unsupported("Unknown course")
        return answer(
            course["total_modules" if name == "course_modules" else "passing_grade"]
        )
    batch = re.search(r"batch-\d{4}-[a-z]", q)
    mentor = re.search(r"mnt\d+", q)
    dept = next(
        (
            r["department"]
            for r in records.mentors.values()
            if r["department"].casefold() in q and "department" in q
        ),
        None,
    )
    if not any((batch, mentor, dept, course)) and name != "mentor_max_red":
        raise Unsupported("Missing student or cohort identifier")
    group = [
        s
        for s in records.students.values()
        if (not course or s.course == course)
        and (not batch or s.info["batch"].lower() == batch[0])
        and (not mentor or s.info["mentor_id"].lower() == mentor[0])
        and (not dept or records.mentors[s.info["mentor_id"]]["department"] == dept)
    ]
    if not group and "if none" not in q:
        raise Unsupported("Empty cohort")

    def att(s):
        return attendance(s.sessions)

    def red(s):
        return alert(s.grade, att(s)) == 1

    if name == "group_count":
        return answer(len(group))
    if name == "group_grade":
        value = mean(s.grade for s in group) if group else 0
        return answer(len(group), 0, value) if course and batch else answer(value)
    if name == "group_completion":
        return answer(mean(s.completion for s in group))
    if name == "group_attendance":
        return answer(mean(att(s) for s in group))
    if name == "red_count":
        return answer(sum(red(s) for s in group))
    if name == "mentor_max_red":
        return answer(
            max(
                Counter(s.info["mentor_id"] for s in group if red(s)).values(),
                default=0,
            )
        )
    if name in ("green_pct", "risk_pct", "passing_pct"):
        pred = {
            "green_pct": lambda s: alert(s.grade, att(s)) == 4,
            "risk_pct": lambda s: s.progress == 4,
            "passing_pct": lambda s: s.passed,
        }[name]
        count = sum(pred(s) for s in group)
        return answer(count, len(group), 100 * count / len(group))
    if name in ("red_mean_grade", "failing_attendance", "failing_deficit"):
        selected = [
            s for s in group if (red(s) if name == "red_mean_grade" else not s.passed)
        ]
        metric = {
            "red_mean_grade": lambda s: s.grade,
            "failing_attendance": att,
            "failing_deficit": lambda s: float(s.course["passing_grade"]) - s.grade,
        }[name]
        return answer(len(selected), 0, mean(map(metric, selected)) if selected else 0)
    if name in ("grade_count", "low_attendance_count"):
        match = re.search(r"(?:grade of|attendance below) (\d+(?:\.\d+)?)", q)
        if not match:
            raise Unsupported("Missing threshold")
        threshold = float(match[1])
        count = sum(
            (s.grade >= threshold if name == "grade_count" else att(s) < threshold)
            for s in group
        )
        return answer(count, threshold, count)
    if name == "highest_compliant_grade":
        qualified = [s.grade for s in group if att(s) >= 75]
        return answer(len(qualified), 75, max(qualified, default=0))
    if name == "top_grade_attendance":
        top = max(group, key=lambda s: s.grade)
        return answer(top.grade, 0, att(top))
    if name == "lowest_attendance_grade":
        low = min(group, key=att)
        return answer(att(low), 0, low.grade)
    raise Unsupported("Operation requires a student ID")
