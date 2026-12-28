"""Joint angles (degrees) at which pose correctives are baked (posebake.py), per joint kind and
degree of freedom. Kept apart from the solver: adding angles here only solves the new samples
(each sample is cached on disk)."""
SAMPLES = {
    "elbow": {"flex": [45, 90, 120, 145]},
    "shoulder": {"abd": [45, 90, 135, 180], "flex": [45, 90, 135, 180]},
    "hip": {"flex": [45, 90, 120, 150], "abd": [30, 60, 90]},
    "knee": {"flex": [70, 140]},
}
