# Export beMTPL97, freMTPL2freq, freMTPL2sev and ausprivauto0405 from CASdatasets to CSV.
#
# Usage (from R or RStudio):   source("export_casdatasets.R")
# Or from a terminal:          Rscript export_casdatasets.R
#
# Output: a folder "casdata_export" next to where you run it, holding one gzipped CSV per
# dataset (open in Python with pandas.read_csv, or unzip to plain CSV), plus a checks file.
# Upload the whole folder's files back to the chat.

out_dir <- "casdata_export"   # run this script from the data/ folder
gzip_csv <- TRUE          # FALSE writes plain .csv (freMTPL2freq is then about 60 MB)

# ---- 1. Install CASdatasets if needed -------------------------------------------------
if (!requireNamespace("CASdatasets", quietly = TRUE)) {
  for (p in c("xts", "zoo", "sp", "survival", "lattice")) {
    if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
  }
  ok <- tryCatch({
    install.packages("CASdatasets", repos = "https://cas.uqam.ca/pub/", type = "source")
    requireNamespace("CASdatasets", quietly = TRUE)
  }, error = function(e) FALSE, warning = function(w) FALSE)
  if (!isTRUE(ok)) {
    message("Main repository failed; trying the GitHub copy instead.")
    if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", repos = "https://cloud.r-project.org")
    # The GitHub copy is large (about 250 MB of data), so this step can take several minutes.
    options(timeout = max(1200, getOption("timeout")))
    remotes::install_github("dutangc/CASdatasets", upgrade = "never")
  }
}
suppressPackageStartupMessages(library(CASdatasets))

# ---- 2. Load and clean ----------------------------------------------------------------
data(beMTPL97)
data(freMTPL2freq)
data(freMTPL2sev)
data(ausprivauto0405)

clean <- function(df) {
  df <- as.data.frame(df)
  for (v in names(df)) {
    x <- df[[v]]
    if (is.factor(x)) df[[v]] <- as.character(x)        # factors -> labels, not codes
    else if (inherits(x, "table")) df[[v]] <- as.numeric(x)  # some versions store ClaimNb oddly
  }
  df
}
sets <- list(
  beMTPL97        = clean(beMTPL97),
  freMTPL2freq    = clean(freMTPL2freq),
  freMTPL2sev     = clean(freMTPL2sev),
  ausprivauto0405 = clean(ausprivauto0405)
)
# freMTPL2: claim counts must be whole numbers; policy ids must not print in scientific form
sets$freMTPL2freq$ClaimNb <- as.integer(round(sets$freMTPL2freq$ClaimNb))
sets$freMTPL2freq$IDpol   <- format(sets$freMTPL2freq$IDpol, scientific = FALSE, trim = TRUE)
sets$freMTPL2sev$IDpol    <- format(sets$freMTPL2sev$IDpol,  scientific = FALSE, trim = TRUE)

# ---- 3. Write files -------------------------------------------------------------------
dir.create(out_dir, showWarnings = FALSE)
for (nm in names(sets)) {
  path <- file.path(out_dir, paste0(nm, if (gzip_csv) ".csv.gz" else ".csv"))
  con <- if (gzip_csv) gzfile(path, "w") else file(path, "w")
  write.csv(sets[[nm]], con, row.names = FALSE, na = "")
  close(con)
}

# ---- 4. Checks ------------------------------------------------------------------------
# freMTPL2 was revised in CASdatasets 1.2-1 (Sept 2024): 677,991 / 26,444 rows.
# Older versions, used in much of the literature, have 678,013 / 26,639 rows. Both are accepted.
expected_rows <- list(beMTPL97 = 163212, freMTPL2freq = c(677991, 678013),
                      freMTPL2sev = c(26444, 26639), ausprivauto0405 = 67856)
chk <- file.path(out_dir, "checks.txt")
sink(chk)
cat("CASdatasets version:", as.character(packageVersion("CASdatasets")), "\n")
cat("R version:", R.version.string, "\n\n")
for (nm in names(sets)) {
  df <- sets[[nm]]
  flag <- if (nrow(df) %in% expected_rows[[nm]]) "OK" else
    paste("DIFFERS from expected", paste(expected_rows[[nm]], collapse = " or "))
  cat("==", nm, ":", nrow(df), "rows x", ncol(df), "cols -", flag, "\n")
  cat("   columns:", paste(names(df), collapse = ", "), "\n")
  cat("   missing values:", sum(is.na(df)), "\n\n")
}
cat("File MD5 checksums:\n")
print(tools::md5sum(list.files(out_dir, pattern = "\\.csv", full.names = TRUE)))
sink()
cat(readLines(chk), sep = "\n")
message("\nDone. Upload the files in '", normalizePath(out_dir), "' to the chat.")
