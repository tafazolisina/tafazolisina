# MATLAB Reference-to-BibTeX Agent

This folder contains a small MATLAB agent that parses unstructured references and writes a BibTeX library you can import into Zotero.

## Files

- `ReferenceBibtexAgent.m`  
  Object-oriented wrapper ("agent") to run conversions.
- `refs2bibtex.m`  
  Core parser and BibTeX writer.

## Quick Start

```matlab
refs = [
    "Smith, J., & Doe, A. (2024). Neural coding in cortex. Journal of Brain Science, 12(3), 101-118. https://doi.org/10.1000/xyz123"
    "Brown, K. (2022). Practical signal processing. MIT Press."
    "Lee, M. and Patel, R. 2021. Closed-loop control in hippocampus. In Proceedings of Neural Systems Conference, 55-62."
];

agent = ReferenceBibtexAgent();
entries = agent.buildBibtex(refs, "zotero-library.bib");
```

## Using a Text File as Input

Create a text file with one reference per line, then:

```matlab
agent = ReferenceBibtexAgent();
entries = agent.buildBibtex("references.txt", "zotero-library.bib");
```

## Import into Zotero

1. Open Zotero.
2. Go to **File -> Import...**
3. Select `zotero-library.bib`.
4. Confirm import.

## Notes

- The parser is heuristic and works best with relatively standard reference formats.
- It attempts to detect:
  - author(s)
  - year
  - title
  - journal/booktitle
  - volume/number/pages
  - DOI/URL
- Entry type is inferred as `article`, `book`, `inproceedings`, or `misc`.
