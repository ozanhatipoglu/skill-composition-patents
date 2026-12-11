# Replication guide

*Skill Composition, Patent Duration, and Innovation*

## Data

No external data. All inputs are in the archive.

## Run everything

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python reproduce.py

| Task | Command |
| --- | --- |
| Local calculations | `python replicate.py`, then `python publication.py` |
| Numerical tests | `python -m unittest -v` |
| Wider exercise | `python build.py` in `wide_policy/` |

## Main manuscript

| Item | Run |
| --- | --- |
| Figure 1 | No computation |
| Figure 2 | `publication.py` |
| Figure 3 | `publication.py` |
| Figure 4 | `publication.py` |
| Figure 5 | `publication.py` |
| Figure 6 | No computation |
| Figure 7 | No computation |
| Figure 8 | `publication.py` |
| Figure 9 | `publication.py` |
| Figure 10 | `publication.py` |
| Table 1 | `replicate.py` |
| Table 2 | `publication.py` |
| Table 3 | `publication.py` |
| Table 4 | `publication.py` |
| Table 5 | `publication.py` |

## Technical appendix

| Item | Run |
| --- | --- |
| Figure C.1 | `publication.py` |
| Table C.1 | `publication.py` |
| Table C.2 | `publication.py` |
| Table F.1 | `replicate.py`, then `publication.py` |
| Table F.2 | `publication.py` |
| Table F.3 | `publication.py` |
| Table F.4 | `replicate.py` |
| Figure F.1 | `replicate.py` |

## Supplementary 10–30-year exercise

| Item | Run |
| --- | --- |
| Solve paths | `wide_policy/scan.py` |
| Table and figures | `wide_policy/build.py` |
