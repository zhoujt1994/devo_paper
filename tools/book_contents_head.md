# Walk-through of the analyses

These pages follow the Results section of the paper, paragraph by paragraph. Each page takes one part of the paper from its
input data to its figure panels. Read the pages in order to follow a whole analysis, or open the page of a panel to find the
code that produces it.

## How a page is organised

- The head of a page names the Results section, the paragraph of the main text (by its opening words) and the figure panels.
- A page is a list of steps, numbered from 1. A step states what it does, the command, the inputs, the outputs and the
  scripts. The scripts are separate files in `pipeline/` (data preparation, training, inference, scoring) and `code/`
  (plotting); the pages link to them.
- A figure panel is drawn by a step of its own, at the place where its input table is complete. The image of the panel is
  shown in that step.
- The first page of each Results section lists the data to download, the software and the folder conventions of that section.
- Commands are written for the root of the repository, after `source pipeline/env.sh`. This file sets `DEVO_PAPER_DATA`
  (downloaded data) and `DEVO_PAPER_WORK` (everything that the steps write).
