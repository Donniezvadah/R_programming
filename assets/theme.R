# Shared look for every figure on the site
suppressPackageStartupMessages({ library(ggplot2); library(patchwork) })
.root <- rprojroot::find_root("_quarto.yml")
if (requireNamespace("systemfonts", quietly = TRUE) && !("Course" %in% systemfonts::registry_fonts()$family))
  systemfonts::register_font("Course", plain = file.path(.root, "assets/fonts/plot-Regular.ttf"),
                             bold = file.path(.root, "assets/fonts/plot-Bold.ttf"))
ink <- "#16243b"; muted <- "#5a6b80"; rule <- "#d5dee8"
state_col <- c("1" = "#2456a6", "2" = "#c2385a", "3" = "#d98e04")
theme_set(theme_minimal(base_size = 15, base_family = "Course") + theme(
  text = element_text(colour = ink), axis.text = element_text(colour = muted, size = 12.5),
  axis.title = element_text(size = 13.5), axis.title.x = element_text(margin = margin(t = 8)),
  axis.title.y = element_text(margin = margin(r = 10)), plot.margin = margin(8, 16, 6, 6), plot.title = element_text(face = "bold", size = 16),
  plot.title.position = "plot", plot.subtitle = element_text(colour = muted, size = 13),
  strip.text = element_text(face = "bold", hjust = 0, size = 13.5),
  panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = rule, linewidth = 0.35),
  legend.position = "top", legend.justification = "left", legend.title = element_text(size = 12.5),
  plot.background = element_rect(fill = "white", colour = NA)))
update_geom_defaults("line", list(linewidth = 0.7, colour = ink))
update_geom_defaults("point", list(colour = ink))
knitr::opts_chunk$set(echo = TRUE, message = FALSE, warning = FALSE, comment = "#>",
                      dev = "ragg_png", dpi = 110, fig.width = 9, fig.height = 4.4, out.width = "100%")
# every figure gets alternative text for screen readers: its caption, without the markup
knitr::opts_hooks$set(fig.cap = function(options) {
  if (is.null(options$fig.alt))
    options$fig.alt <- gsub("%", " percent", gsub("[$\\\\`*{}\"]", "", options$fig.cap))
  options
})
options(digits = 4, width = 84)
