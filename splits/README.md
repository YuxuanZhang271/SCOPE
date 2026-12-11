# Gastro28 case split v1

`gastro28_case_split_v1.json` is the canonical case-wise split; the three
`.txt` files are convenient plain-text copies. No case is divided by frame.
The split is 20 train / 4 validation / 4 test and assigns each of the 28
available dataset cases exactly once.

The split was selected to spread semantic and phase support while preserving
the pilot validation case S07 and test case S05. Semantic ID 21 occurs only in
S04, which is in training, so that class cannot be independently validated or
tested by case. Semantic ID 27 occurs only in S20, S21, and S30; those cases
are assigned to train, validation, and test respectively. Validation has no
case support for semantic IDs 19, 20, and 21; test has no case support for IDs
21 and 22, so those rare categories cannot receive a cross-case metric in those
groups.

Fifteen cases have incomplete 30 Hz flow PGT. They remain usable for tasks
whose targets are present. Training and evaluation must mark missing flow
pairs invalid; they must never interpret missing pairs as zero flow.
The split contains 7 complete-flow cases in train, 3 in validation, and 3 in
test. The remaining cases in each group have partial flow coverage.

The split manifest does not modify or move any dataset files. Source semantic
TXT labels and `Temporal_class_refined/Sxx.txt` annotations remain unchanged.
