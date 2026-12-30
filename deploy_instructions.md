# Publishing the site

The site is a Quarto website, served by GitHub Pages from the `gh-pages` branch.

## Publish

From the project folder:

```bash
quarto publish gh-pages
```

This renders the site and pushes it to the `gh-pages` branch. The page updates a minute or two later at
<https://donniezvadah.github.io/R_programming/>.

Code results are stored in `_freeze/`, so publishing does not re-run any R or C++.
Commit `_freeze/` along with your changes.

The rendered site is also in the repository, in `_book/`. To publish it exactly as it is, without rendering
and without any R packages:

```bash
quarto publish gh-pages --no-render
```

## Preview while editing

```bash
quarto preview
```

A page's code runs again only when you change that page. To re-run code you need the packages in
`tools/install_packages.R` and a C++ compiler (Rtools on Windows, Xcode command line tools on macOS).

If you change `hmm/code/*`, re-render the chapters that use it:

```bash
quarto render hmm
```

## Where things are

| Path | Contents |
|---|---|
| `_quarto.yml` | Navigation, sidebars, theme |
| `index.qmd` | Home page |
| `[1-6]_*.md`, `Forecasting.Rmd` | R course |
| `hmm/`, `rcpp/`, `bayes/` | The other three tracks |
| `references.bib` | Bibliography |
| `assets/theme.scss` | Look of the site |
| `assets/theme.R` | Look of the plots |
| `assets/viz.js` | Interactive figures |
| `tools/make_diagrams.py` | Draws the static diagrams |

To place an interactive figure in a page:

```html
<div data-viz="sampler" data-mode="hmc"></div>
```

Available: `hmm-live`, `trellis` (`forward`, `viterbi`, `ffbs`), `em`, `sampler` (`mh`, `gibbs`, `hmc`, `all`),
`leapfrog`, `particles`, `beta`, `pi`, `shrink`, `proxy`, `cache`.
