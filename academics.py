"""Local calculations for the bundled SkillBridge policy snapshot."""

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

AS_OF = date(2025, 1, 15)
WEIGHTS = {"quiz": 0.20, "assignment": 0.30, "project": 0.25, "exam": 0.25}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def components(records):
    points = defaultdict(float)
    maxima = defaultdict(float)
    for row in records:
        kind = row["type"]
        points[kind] += float(row["scored"])
        maxima[kind] += float(row["max_score"])
    return {k: 100 * points[k] / maxima[k] if maxima[k] else 0 for k in WEIGHTS}


def attendance(records, weighted=True):
    earned = total = 0
    for row in records:
        weight = 1.5 if weighted and row["session_type"] == "lab" else 1
        total += weight
        earned += weight * {"present": 1, "late": 0.5, "absent": 0}[row["status"]]
    if not total:
        raise ValueError("No applicable attendance records")
    return 100 * earned / total


def alert(grade, attended):
    if grade < 50 or attended < 60:
        return 1
    if grade < 65 or attended < 70:
        return 2
    return 4 if grade >= 75 and attended >= 75 else 3


@dataclass
class Student:
    info: dict
    course: dict
    marks: list
    sessions: list
    averages: dict

    @property
    def grade(self):
        return sum(self.averages[k] * w for k, w in WEIGHTS.items())

    @property
    def passed(self):
        return self.grade >= float(self.course["passing_grade"])

    @property
    def current(self):
        return int(self.info["current_module"])

    @property
    def expected(self):
        days = (AS_OF - date.fromisoformat(self.info["enrollment_date"])).days
        return min(int(self.course["total_modules"]), max(0, days / 21))

    @property
    def progress(self):
        lag = self.expected - self.current
        return 1 if lag <= 0 else 2 if lag <= 1 else 3 if lag <= 3 else 4

    @property
    def completion(self):
        return 100 * self.current / int(self.course["total_modules"])


class Records:
    def __init__(self, root):
        data = root / "Dataset"
        self.courses = {r["course_id"]: r for r in rows(data / "courses.csv")}
        self.mentors = {r["mentor_id"]: r for r in rows(data / "mentors.csv")}
        marks, sessions = defaultdict(list), defaultdict(list)
        for row in rows(data / "assessments.csv"):
            marks[row["student_id"], row["course_id"]].append(row)
        for row in rows(data / "attendance.csv"):
            sessions[row["student_id"]].append(row)
        self.students = {}
        for row in rows(data / "students.csv"):
            sid, cid = row["student_id"], row["course_enrolled"]
            assessments = marks[sid, cid]
            self.students[sid] = Student(
                row,
                self.courses[cid],
                assessments,
                sessions[sid],
                components(assessments),
            )

        names = {s.info["student_name"] for s in self.students.values()}
        names.update(mentor["mentor_name"] for mentor in self.mentors.values())
        self._names = re.compile(
            r"\b(?:"
            + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
            + r")\b",
            re.IGNORECASE,
        )

    def provider_question(self, question):
        """Remove known roster names and record IDs before sending a query to a provider."""
        question = self._names.sub("person", question)
        return re.sub(
            r"\b(?:STU|MNT|ASM)\d+\b", "record", question, flags=re.IGNORECASE
        )
