"""The tasks and metrics of the embryo benchmark, in the order in which Figures S2, S4, S7 and S8 draw them.

TASKS is a list of (task heading, [(score key, panel title), ...]). The score key is `<source>|<column>`:
the source names the score table (see `plot_figS7_S8_ablation.parts`) and the column the metric in that table.
`colname` gives the name of the same metric in the score cache.
"""

TASKS = [
    ("Task 1  mouse expression change",
     # all one-step metrics, then all rollout ("Iter") metrics
     [("sub|delta_pearson", "1-step per-CT delta"), ("sub|fc_pearson", "1-step per-CT log-FC"),
      ("sub|delta_pearson_pop", "1-step pop delta"), ("sub|fc_pearson_pop", "1-step pop log-FC"),
      ("sub|proportion_corr", "1-step prop corr"), ("sub|ct_coverage_ratio", "1-step CT coverage"),
      ("sub|pearson", "1-step profile r"), ("sub|r2", "1-step profile r2"),
      ("roll|delta_pearson_gensrc", "Iter per-CT delta"),
      ("roll|fc_pearson_gensrc", "Iter per-CT log-FC"),
      ("roll|delta_pearson_pop_gensrc", "Iter pop delta"),
      ("roll|fc_pearson_pop_gensrc", "Iter pop log-FC"),
      ("roll|proportion_corr", "Iter prop corr"), ("roll|ct_coverage_ratio", "Iter CT coverage"),
      ("roll|pearson", "Iter profile r"), ("roll|r2", "Iter profile r2")]),
    ("Task 2  zebrafish expression change",
     [("zsub|delta_pearson", "1-step per-CT delta"), ("zsub|fc_pearson", "1-step per-CT log-FC"),
      ("zsub|delta_pearson_pop", "1-step pop delta"), ("zsub|fc_pearson_pop", "1-step pop log-FC"),
      ("zsub|proportion_corr", "1-step prop corr"), ("zsub|ct_coverage_ratio", "1-step CT coverage"),
      ("zsub|pearson", "1-step profile r"), ("zsub|r2", "1-step profile r2"),
      ("zroll|delta_pearson_gensrc", "Iter per-CT delta"),
      ("zroll|fc_pearson_gensrc", "Iter per-CT log-FC"),
      ("zroll|delta_pearson_pop_gensrc", "Iter pop delta"),
      ("zroll|fc_pearson_pop_gensrc", "Iter pop log-FC"),
      ("zroll|proportion_corr", "Iter prop corr"), ("zroll|ct_coverage_ratio", "Iter CT coverage"),
      ("zroll|pearson", "Iter profile r"), ("zroll|r2", "Iter profile r2")]),
    ("Task 3  cell-type specificity",
     [("td|all_step_dir", "step dir"), ("td|all_step_r", "step r"),
      ("td|all_swing_ctcorr", "step CT-corr"), ("td|all_top1ct", "step top1 CT")]),
    ("Task 4  non-linear dynamics",
     [("td|nl_step_r", "non-lin step r"), ("td|nl_step_dir", "non-lin step dir")]),
    ("Task 5  mouse cell-type transition",
     [("ctm|top1", "ctmap top1"), ("ctm|row_r", "ctmap row r"),
      ("ctm|od_top1", "off-diag top1"), ("ctm|od_row_r", "off-diag row r"),
      ("ctmroll|top1", "Iter ctmap top1"), ("ctmroll|row_r", "Iter ctmap row r"),
      ("ctmroll|od_top1", "Iter off-diag top1"), ("ctmroll|od_row_r", "Iter off-diag row r")]),
    ("Task 6  zebrafish cell-type transition",
     [("ctmz|top1", "ctmap top1"), ("ctmz|row_r", "ctmap row r"),
      ("ctmz|od_top1", "off-diag top1"), ("ctmz|od_row_r", "off-diag row r"),
      ("ctmzroll|top1", "Iter ctmap top1"), ("ctmzroll|row_r", "Iter ctmap row r"),
      ("ctmzroll|od_top1", "Iter off-diag top1"), ("ctmzroll|od_row_r", "Iter off-diag row r")]),
    # Task 7: three metrics, all on expression standardized across the specified fates
    #   steer multiclass    nearest real centroid among all 9 fates     chance 1/9
    #   steer pairwise      specified fate A against specified fate B   chance 0.5
    #   steer marker corr   per-gene correlation across cell types      chance 0
    ("Task 7  language-based cell generation",
     [("t6all|landed_acc_zself", "steer multiclass"),
      ("t6|two_way_zmk", "steer pairwise"),
      ("t6|marker_corr", "steer marker corr")]),
]


def colname(task, mlab):
    """Task heading and panel title -> column name of the score cache ("Task 1  mouse ..." -> "Task1_...")."""
    t = task.split()[0] + task.split()[1]
    m = (mlab.replace("per-CT", "perCT").replace("log-FC", "logFC").replace("non-lin ", "nl_")
             .replace("1-step", "1step")
             .replace("off-diag", "offdiag").replace(" ", "_").replace("-", "_"))
    return f"{t}_{m}"
