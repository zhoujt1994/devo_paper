"""Study folds of the organoid benchmark (Figure 3A, 3B, S9B, S9C).

Twenty studies are split into five folds. Each fold is held out in turn; the model that scores a study was trained on the other
four folds and on the four train-only studies. Keys: `brain_*` = brain organoids, `int_*` = intestine, `lung_*` = lung,
`panc_*` = pancreas.
"""
ORGANOID_FOLDS = {
    1: ["brain_pau", "brain_sam", "int_cap", "panc_li"],
    2: ["brain_uzq", "brain_bow", "int_yu"],
    3: ["brain_fle", "brain_bha", "lung_hei", "panc_wie"],
    4: ["brain_tre", "brain_vel", "brain_kan", "int_hol"],
    5: ["brain_he", "brain_fio", "brain_pel", "brain_tru", "panc_augv"],
}
ORGANOID_FOLD_TRAIN_ONLY = ["brain_xia", "brain_hua", "brain_and", "brain_miu"]
STUDIES = [s for f in ORGANOID_FOLDS.values() for s in f]

# display name of each held-out study
STUDY_NAME = {"brain_pau": "Paulsen", "brain_sam": "Samarasinghe", "int_cap": "Capeling (int.)", "panc_li": "Li (panc.)",
              "brain_uzq": "Uzquiano", "brain_bow": "Bowles", "int_yu": "Yu (int.)", "brain_fle": "Fleck", "brain_bha": "Bhaduri",
              "lung_hei": "Hein (lung)", "panc_wie": "Wiedenmann (panc.)", "brain_tre": "Treutlein", "brain_vel": "Velasco",
              "brain_kan": "Kanton", "int_hol": "Holloway (int.)", "brain_he": "He", "brain_fio": "Fiorenzano",
              "brain_pel": "Pellegrini", "brain_tru": "Trujillo", "panc_augv": "Augsornworawat (panc.)"}
assert set(STUDIES) == set(STUDY_NAME)
