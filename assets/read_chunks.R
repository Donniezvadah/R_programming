# knitr::read_chunk() only understands labels that start with "#".
# This does the same job for C++ and Stan files, whose labels look like
#   // ---- name ----
read_slash_chunks <- function(path) {
  l <- readLines(path)
  at <- grep("^// ---- .+ ----$", l)
  end <- c(at[-1] - 1, length(l))
  for (k in seq_along(at)) {
    code <- l[seq(at[k] + 1, end[k])]
    while (length(code) && !nzchar(trimws(code[length(code)]))) {
      code <- code[-length(code)]
    }
    label <- sub("^// ---- (.+) ----$", "\\1", l[at[k]])
    knitr::knit_code$set(setNames(list(code), label))
  }
}
