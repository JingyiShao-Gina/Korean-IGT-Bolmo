# Paper draft (Field Matters 2027, short paper, 4 pages)

`main.tex`, `references.bib`, `figures/`, and the official ACL style (`acl.sty`, `acl_natbib.bst`, from
acl-org/acl-style-files). Overleaf: New Project → Upload Project → the zip of this folder; compiler pdfLaTeX.

## Red = not final
- `\pred{}` / `\pend` (shown as red ??.?): a number from a run that has not finished.
- `\predtext{}`: a sentence whose claim depends on such a run. If the result disagrees, rewrite the sentence.
- `\todo{}` (orange): something to write or check.
Before submission `grep -n "\\pred\|\\pend\|\\todo" main.tex` must return nothing.

| Where | Waiting for | Who |
|---|---|---|
| Abstract, §1, §6 (Table 4), §7 (Table 5), Conclusion, Limitations | Jejueo E1/E2; Ainu E1; Tsez E2 seeds 43/44; Tsez Latin input; Jejueo jamo input | Soyeong, Gina, Theo |
| §5, last paragraph | Tsez mono 3-shot 6 epochs | Theo |
| Table 1, bibliography | Ainu corpus source and licences | team |

## Sources
- Every number not in red comes from `results/` on the `soyeong/*` branches (unified test scores, multilingual
  diagnostics, `results/capacity/`, `results/lexicon_hints/`, `evaluation/lexical_*`).
- `references.bib`: ACL Anthology entries are the Anthology's own BibTeX; arXiv entries are arXiv's BibTeX with
  the published venue added. Only `ainu-corpus` is a placeholder.
- Figure 1: `python paper/figures/make_fig_frequency.py` (data in `figures/data/`).
