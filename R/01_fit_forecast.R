# Random Forest forecast — tree growth and mortality
# Called by run_forecast.R or directly: Rscript R/01_fit_forecast.R

.libPaths(c("/projectnb/dietzelab/cwebb16/R_libs", .libPaths()))

library(aws.s3)
library(yaml)
library(readr)
library(dplyr)
library(ranger)   # fast RF implementation

cfg   <- read_yaml("config.yml")
tcfg  <- cfg$targets[[cfg$target]]
set.seed(cfg$model$random_seed)

# ── S3 setup ───────────────────────────────────────────────────────────────────
Sys.setenv(
  AWS_ACCESS_KEY_ID     = Sys.getenv("OSN_KEY"),
  AWS_SECRET_ACCESS_KEY = Sys.getenv("OSN_SECRET"),
  AWS_DEFAULT_REGION    = ""
)
base_url <- gsub("https://", "", cfg$s3$endpoint)

# ── Load covariates from S3 ───────────────────────────────────────────────────
message("Reading covariates from S3...")
covariate_url <- paste0(cfg$s3$endpoint, "/", cfg$s3$read_bucket, "/", tcfg$covariate_s3_key)
covs <- readr::read_csv(covariate_url, show_col_types = FALSE) |>
  mutate(log_dbh_init = log(dbh_init)) |>
  filter(dbh_init > 0, is.finite(log_dbh_init))

# Species grouping (consistent with LM pipeline)
common_species <- covs |> count(species, sort = TRUE) |>
  filter(n >= 20) |> pull(species)
covs <- covs |> mutate(species_grp = factor(
  if_else(species %in% common_species, species, "Other"),
  levels = c(sort(common_species), "Other")
))

features <- c("log_dbh_init", "species_grp", tcfg$covariates)

# ── Fit and forecast for each interval ────────────────────────────────────────
all_forecasts <- list()

for (iv in tcfg$intervals) {
  message(sprintf("\n=== Interval %s (%d -> %d) ===", iv$name, iv$start_year, iv$end_year))

  # Filter to rows with valid data for this interval
  train_g <- covs |>
    filter(!is.na(growth_cm_yr), is.na(dead_0621) | dead_0621 == 0L) |>
    filter(if_all(all_of(intersect(features, names(covs))), ~ !is.na(.)))

  train_m <- covs |>
    filter(!is.na(dead_0621)) |>
    filter(if_all(all_of(intersect(features, names(covs))), ~ !is.na(.)))

  feat_avail <- intersect(features, names(covs))

  # --- Growth RF ---
  message("  Fitting growth RF (n=", nrow(train_g), ")")
  rf_growth <- ranger::ranger(
    formula   = as.formula(paste("growth_cm_yr ~", paste(feat_avail, collapse = " + "))),
    data      = train_g,
    num.trees = cfg$model$n_trees,
    min.node.size = cfg$model$min_node_size,
    seed      = cfg$model$random_seed
  )

  # --- Mortality RF ---
  message("  Fitting mortality RF (n=", nrow(train_m), ")")
  train_m_rf <- train_m |> mutate(dead_0621 = factor(dead_0621))
  rf_mort <- ranger::ranger(
    formula      = as.formula(paste("dead_0621 ~", paste(feat_avail, collapse = " + "))),
    data         = train_m_rf,
    num.trees    = cfg$model$n_trees,
    min.node.size = cfg$model$min_node_size,
    probability  = TRUE,   # predict class probabilities
    seed         = cfg$model$random_seed
  )

  # --- Predictions (in-sample; replace with new-tree data when available) ---
  pred_growth <- predict(rf_growth, data = train_g)$predictions
  pred_mort   <- predict(rf_mort,   data = train_m_rf)$predictions[, "1"]

  # --- Build EFI-format submission ---
  target_datetime <- as.Date(paste0(iv$end_year, "-01-01"))
  ref_datetime    <- as.Date(paste0(iv$start_year, "-01-01"))

  forecast_growth <- data.frame(
    model_id           = tcfg$model_id,
    datetime           = target_datetime,
    reference_datetime = ref_datetime,
    site_id            = tcfg$site_id,
    family             = "normal",
    parameter          = "mu",
    variable           = "growth_cm_yr",
    prediction         = pred_growth,
    project_id         = cfg$project_id,
    duration           = tcfg$duration,
    interval           = iv$name
  )

  forecast_mort <- data.frame(
    model_id           = tcfg$model_id,
    datetime           = target_datetime,
    reference_datetime = ref_datetime,
    site_id            = tcfg$site_id,
    family             = "bernoulli",
    parameter          = "prob",
    variable           = "dead_0621",
    prediction         = pred_mort,
    project_id         = cfg$project_id,
    duration           = tcfg$duration,
    interval           = iv$name
  )

  all_forecasts[[iv$name]] <- bind_rows(forecast_growth, forecast_mort)
  message(sprintf("  Growth R²: %.3f | Mortality OOB error: %.3f",
                  rf_growth$r.squared,
                  rf_mort$prediction.error))
}

# ── Combine and write to S3 ───────────────────────────────────────────────────
combined <- bind_rows(all_forecasts)
forecast_file <- paste0("tree-", Sys.Date(), "-", tcfg$model_id, ".csv.gz")

write_csv(combined, forecast_file)

s3_key <- paste0(cfg$s3$submissions_path, "/", forecast_file)
message("\nUploading to s3://", cfg$s3$write_bucket, "/", s3_key)

aws.s3::put_object(
  file      = forecast_file,
  object    = s3_key,
  bucket    = cfg$s3$write_bucket,
  base_url  = base_url,
  use_https = TRUE,
  region    = ""
)

unlink(forecast_file)
message("Done. Rows written: ", nrow(combined))
