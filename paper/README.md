# Paper draft (Field Matters 2027, short paper)

`main.tex`, `references.bib`, `figures/`, and the official ACL style (`acl.sty`, `acl_natbib.bst`, from
(it contains `acl.sty` and `acl_natbib.bst`).

**Overleaf:** New Project → Upload Project → the zip of this folder; then add `acl.sty` and `acl_natbib.bst` from
the ACL template (Menu → Copy project from the template, or download them from
https://github.com/acl-org/acl-style-files). Compiler: pdfLaTeX.

## Expected numbers (red, `\pred{}`): replace before submission

| Where | Expected | Comes from |
|---|---|---|
| Table 2, multi 3-shot 6 epochs | 46.5 / 21.0 / 12.5 | Gina's run |
| Table 2, + Korean | 45.5 / 18.5 / 11.5 | Theo's run |
| Table 2 and §4, Tsez mono 3-shot 6 epochs | 16.5 | Gina / Theo |
| Table 6 and §6, E1 (all-linear) | 16.0 (seen 20, unseen 4) | `lexicon_hints`, Soyeong |
| Table 6, abstract and §6, E2 (all-linear + hints) | 38.0 (seen 70, unseen 4; "almost entirely on seen words") | `lexicon_hints`, Soyeong |
| Table 6, E2 + dictionary | 55 (and "adds 17 points" in §6) | CPU after E2 |

The text around each expected number states a finding (e.g. "the hints raise accuracy ... almost all on seen
words"). If the real number disagrees, rewrite that sentence, not only the number.

Every other number comes from `results/` (unified test scores, `evaluation/lexical_*.csv`,
`results/capacity/`, the multilingual diagnostics). Orange `[TODO]` marks text to write or check; every
reference in `references.bib` must be checked against the paper itself.
