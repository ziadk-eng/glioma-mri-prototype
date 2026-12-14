# Glioma MRI Prototype

Repository setup for a 7-person team.

> **Note:** Do not edit, move, or rename anything inside `MRI generator/`.

## Repository Structure & Ownership

| Member | Folder | Entry File |
| --- | --- | --- |
| Member 1 | `MRI generator/` | `MRI generator/synthetic_glioma.py` |
| Member 2 | `simulator/` | `simulator/simulator.py` |
| Member 3 | `teacher/` | `teacher/teacher.py` |
| Member 4 | `student/` | `student/student_lora.py` |
| Member 5 | `training/` | `training/train.py` |
| Member 6 | `evaluation/` | `evaluation/eval.py` |
| Member 7 | `ui/` | `ui/app.py` |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
