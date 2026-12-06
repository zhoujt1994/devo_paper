"""DESeq2 helper (module; used by the DESeq2 steps of methods/3_05_glioblastoma_organoids.md, 3_07_asd_developmental_delay.md and 3_08_asd_token_effect.md). Needs pydeseq2 (0.5.4 was used).

run(counts, meta, design, contrast) -> DataFrame indexed by gene with log2FoldChange, lfcSE, stat, pvalue, padj.
counts: DataFrame samples x genes of integer pseudobulk counts. The replicate is always a donor,
an animal or a sequencing lane, never a cell.
"""
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from pydeseq2.dds import DeseqDataSet   # noqa: E402
from pydeseq2.ds import DeseqStats      # noqa: E402

MIN_TOTAL = 10


def keep_genes(counts):
    """Genes with >= MIN_TOTAL counts in total and a non-zero count in at least half of the samples."""
    c = counts.values
    return (c.sum(0) >= MIN_TOTAL) & ((c > 0).mean(0) >= 0.5)


def run(counts, meta, design, contrast, n_cpus=8):
    counts = counts.loc[:, keep_genes(counts)].round().astype(int)
    meta = meta.loc[counts.index].copy()
    dds = DeseqDataSet(counts=counts, metadata=meta, design=design, quiet=True, n_cpus=n_cpus)
    dds.deseq2()
    st = DeseqStats(dds, contrast=list(contrast), quiet=True, n_cpus=n_cpus)
    st.summary()
    return st.results_df


def logcpm(counts):
    """log2(counts per million + 1) per sample, for effect sizes on samples that were NOT used to select genes."""
    c = counts.values.astype(float)
    return pd.DataFrame(np.log2(c / c.sum(1, keepdims=True) * 1e6 + 1), index=counts.index, columns=counts.columns)
