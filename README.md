# ABT-SCM-code-for-supply-Chain
Integrating AI with Bayesian Tracking in Supply Chain Management




############################################################
# FULL STANDALONE SCRIPT (single paste) — FIXED for select() masking
# Key fix: always namespace tidyverse verbs that are commonly masked
# (dplyr::select, dplyr::filter, dplyr::summarise, tidyr::pivot_*, ggplot2::*)
############################################################

suppressPackageStartupMessages({
  library(tidyr)
  library(ggplot2)
  library(MASS)   # NOTE: MASS has a select() that can mask dplyr::select()
  library(dplyr)
  library(purrr)
  library(igraph)
})

set.seed(123)

############################################################
# 0. Cost / reward & helper functions
############################################################

cost_function <- function(demand, action, h = 1, b = 1) {
  holding <- pmax(action - demand, 0)
  backlog <- pmax(demand - action, 0)
  h * holding + b * backlog
}

reward_function <- function(demand, action, h = 1, b = 1) {
  cost <- cost_function(demand, action, h, b)
  1 / (1 + cost)
}

kf_update <- function(m_prev, P_prev, y_t,
                      phi = 0.9,
                      sigma_state = 2,
                      sigma_obs = 2) {
  m_pred <- phi * m_prev
  P_pred <- phi^2 * P_prev + sigma_state^2
  K <- P_pred / (P_pred + sigma_obs^2)
  m_post <- m_pred + K * (y_t - m_pred)
  P_post <- (1 - K) * P_pred
  list(m = m_post, P = P_post)
}

############################################################
# 1. Environment: latent process + observations
############################################################

simulate_latent_process <- function(T,
                                    phi = 0.9,
                                    mu0 = 20,
                                    sigma_state = 2,
                                    sigma_demand = 3,
                                    sigma_obs = 2,
                                    drift_sd = 5,
                                    drift_period = 50) {
  x <- numeric(T)
  y <- numeric(T)
  demand <- numeric(T)
  
  x[1] <- rnorm(1, mu0, sigma_state)
  demand[1] <- max(rnorm(1, x[1], sigma_demand), 0)
  y[1] <- x[1] + rnorm(1, 0, sigma_obs)
  
  for (t in 2:T) {
    drift <- ifelse(drift_period > 0 && (t %% drift_period == 0),
                    rnorm(1, 0, drift_sd), 0)
    x[t] <- phi * x[t - 1] + drift + rnorm(1, 0, sigma_state)
    demand[t] <- max(rnorm(1, x[t], sigma_demand), 0)
    y[t] <- x[t] + rnorm(1, 0, sigma_obs)
  }
  
  list(x = x, y = y, demand = demand)
}

############################################################
# 2. ABT-SCM (OUR METHOD): tracking + reward-UCB AI module
############################################################

run_abt_scm <- function(env,
                        action_grid,
                        h = 1, b = 1,
                        phi = 0.9,
                        sigma_state = 2,
                        sigma_obs = 2,
                        warmup = 10) {
  T <- length(env$x)
  x <- env$x
  y <- env$y
  demand <- env$demand
  
  m <- numeric(T)
  P <- numeric(T)
  
  m_prev <- mean(demand[1])
  P_prev <- 10^2
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  X_hist <- NULL
  reward_hist <- NULL
  
  for (t in 1:T) {
    upd <- kf_update(m_prev, P_prev, y[t],
                     phi = phi,
                     sigma_state = sigma_state,
                     sigma_obs = sigma_obs)
    m[t] <- upd$m
    P[t] <- upd$P
    belief_mean <- m[t]
    
    if (is.null(X_hist) || t <= warmup || nrow(X_hist) < 4) {
      a_t <- sample(action_grid, 1)
    } else {
      df_hist <- data.frame(
        reward = reward_hist,
        belief_mean = X_hist[, "belief_mean"],
        action = X_hist[, "action"]
      )
      df_hist$action2 <- df_hist$action^2
      
      fit <- stats::lm(reward ~ belief_mean + action + action2, data = df_hist)
      
      newdata <- data.frame(
        belief_mean = rep(belief_mean, length(action_grid)),
        action = action_grid
      )
      newdata$action2 <- newdata$action^2
      
      pred <- stats::predict(fit, newdata = newdata, se.fit = TRUE)
      beta_t <- 2 * log(t + 1)
      ucb_obj <- pred$fit + sqrt(beta_t) * pred$se.fit
      a_t <- action_grid[which.max(ucb_obj)]
    }
    
    actions[t] <- a_t
    
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    new_row <- c(1, belief_mean, a_t, a_t^2)
    if (is.null(X_hist)) {
      X_hist <- matrix(new_row, nrow = 1)
      colnames(X_hist) <- c("intercept", "belief_mean", "action", "action2")
    } else {
      X_hist <- rbind(X_hist, new_row)
    }
    reward_hist <- c(reward_hist, rewards[t])
    
    m_prev <- m[t]
    P_prev <- P[t]
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

############################################################
# 3. Baselines
############################################################

run_ts <- function(env, action_grid, h = 1, b = 1) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  K <- length(action_grid)
  
  alpha <- rep(1, K)
  beta  <- rep(1, K)
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  for (t in 1:T) {
    theta <- stats::rbeta(K, alpha, beta)
    idx <- which.max(theta)
    a_t <- action_grid[idx]
    
    actions[t] <- a_t
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    r <- rewards[t]
    alpha[idx] <- alpha[idx] + r
    beta[idx]  <- beta[idx] + (1 - r)
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

run_sw_ucb <- function(env, action_grid, h = 1, b = 1, window = 50) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  K <- length(action_grid)
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  times_list <- vector("list", K)
  rewards_list <- vector("list", K)
  for (k in 1:K) {
    times_list[[k]] <- integer(0)
    rewards_list[[k]] <- numeric(0)
  }
  
  for (t in 1:T) {
    if (t <= K) {
      idx <- t
    } else {
      ucb <- rep(-Inf, K)
      for (k in 1:K) {
        if (length(times_list[[k]]) == 0) {
          ucb[k] <- Inf
        } else {
          in_window <- which(times_list[[k]] > (t - window))
          n_k <- length(in_window)
          if (n_k == 0) {
            ucb[k] <- Inf
          } else {
            mean_k <- mean(rewards_list[[k]][in_window])
            ucb[k] <- mean_k + sqrt(2 * log(min(t, window)) / n_k)
          }
        }
      }
      idx <- which.max(ucb)
    }
    
    a_t <- action_grid[idx]
    actions[t] <- a_t
    
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    times_list[[idx]] <- c(times_list[[idx]], t)
    rewards_list[[idx]] <- c(rewards_list[[idx]], rewards[t])
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

run_d_ucb <- function(env, action_grid, h = 1, b = 1, gamma_disc = 0.99) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  K <- length(action_grid)
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  N_tilde <- rep(0, K)
  S_tilde <- rep(0, K)
  
  for (t in 1:T) {
    if (t <= K) {
      idx <- t
    } else {
      ucb <- rep(-Inf, K)
      total_N <- sum(N_tilde)
      for (k in 1:K) {
        if (N_tilde[k] == 0) ucb[k] <- Inf
        else {
          mean_k <- S_tilde[k] / N_tilde[k]
          ucb[k] <- mean_k + sqrt(2 * log(total_N) / N_tilde[k])
        }
      }
      idx <- which.max(ucb)
    }
    
    a_t <- action_grid[idx]
    actions[t] <- a_t
    
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    N_tilde <- gamma_disc * N_tilde
    S_tilde <- gamma_disc * S_tilde
    
    N_tilde[idx] <- N_tilde[idx] + 1
    S_tilde[idx] <- S_tilde[idx] + rewards[t]
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

run_sw_ts <- function(env, action_grid, h = 1, b = 1, window = 50) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  K <- length(action_grid)
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  times_list <- vector("list", K)
  rewards_list <- vector("list", K)
  for (k in 1:K) {
    times_list[[k]] <- integer(0)
    rewards_list[[k]] <- numeric(0)
  }
  
  for (t in 1:T) {
    theta <- numeric(K)
    for (k in 1:K) {
      in_window <- which(times_list[[k]] > (t - window))
      r_win <- if (length(in_window) > 0) rewards_list[[k]][in_window] else numeric(0)
      alpha_k <- 1 + sum(r_win)
      beta_k  <- 1 + length(r_win) - sum(r_win)
      theta[k] <- stats::rbeta(1, alpha_k, beta_k)
    }
    idx <- which.max(theta)
    a_t <- action_grid[idx]
    
    actions[t] <- a_t
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    times_list[[idx]] <- c(times_list[[idx]], t)
    rewards_list[[idx]] <- c(rewards_list[[idx]], rewards[t])
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

run_exp3_ix <- function(env, action_grid, h = 1, b = 1, gamma_exp3 = NULL) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  K <- length(action_grid)
  
  if (is.null(gamma_exp3)) {
    gamma_exp3 <- min(1, sqrt(K * log(K) / ((exp(1) - 1) * T)))
  }
  eta <- gamma_exp3 / K
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  w <- rep(1, K)
  
  for (t in 1:T) {
    w_sum <- sum(w)
    p <- (1 - gamma_exp3) * w / w_sum + gamma_exp3 / K
    
    idx <- sample(1:K, size = 1, prob = p)
    a_t <- action_grid[idx]
    actions[t] <- a_t
    
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
    
    r <- rewards[t]
    r_hat <- r / (p[idx] + gamma_exp3 / K)
    w[idx] <- w[idx] * exp(eta * r_hat / K)
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

run_random <- function(env, action_grid, h = 1, b = 1) {
  T <- length(env$x)
  x <- env$x
  demand <- env$demand
  
  actions <- numeric(T)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  regret_reward <- numeric(T)
  
  for (t in 1:T) {
    a_t <- sample(action_grid, 1)
    actions[t] <- a_t
    
    costs[t] <- cost_function(demand[t], a_t, h, b)
    rewards[t] <- reward_function(demand[t], a_t, h, b)
    
    cost_star <- cost_function(demand[t], x[t], h, b)
    reward_star <- reward_function(demand[t], x[t], h, b)
    
    regret_cost[t] <- costs[t] - cost_star
    regret_reward[t] <- reward_star - rewards[t]
  }
  
  list(
    actions = actions,
    costs = costs,
    rewards = rewards,
    regret_cost = regret_cost,
    regret_reward = regret_reward,
    cum_reward = sum(rewards),
    cum_regret_cost = sum(regret_cost),
    cum_regret_reward = sum(regret_reward)
  )
}

############################################################
# 5. Experiment driver
############################################################

run_experiment <- function(n_rep = 30,
                           T = 200,
                           action_grid = seq(0, 40, by = 2),
                           phi = 0.9,
                           mu0 = 20,
                           sigma_state = 2,
                           sigma_demand = 3,
                           sigma_obs = 2,
                           drift_sd = 5,
                           drift_period = 50,
                           warmup = 10,
                           window = 50,
                           gamma_disc = 0.99) {
  
  methods <- c("ABT_SCM", "TS", "SW_UCB", "D_UCB", "SW_TS", "EXP3_IX", "Random")
  n_m <- length(methods)
  
  cum_reward_mat <- matrix(NA_real_, nrow = n_rep, ncol = n_m)
  cum_regret_cost_mat <- matrix(NA_real_, nrow = n_rep, ncol = n_m)
  colnames(cum_reward_mat) <- methods
  colnames(cum_regret_cost_mat) <- methods
  
  for (rep in 1:n_rep) {
    env <- simulate_latent_process(
      T = T, phi = phi, mu0 = mu0,
      sigma_state = sigma_state, sigma_demand = sigma_demand, sigma_obs = sigma_obs,
      drift_sd = drift_sd, drift_period = drift_period
    )
    
    res_abt <- run_abt_scm(env, action_grid, h = 1, b = 1,
                           phi = phi, sigma_state = sigma_state, sigma_obs = sigma_obs,
                           warmup = warmup)
    res_ts <- run_ts(env, action_grid)
    res_sw_ucb <- run_sw_ucb(env, action_grid, window = window)
    res_d_ucb <- run_d_ucb(env, action_grid, gamma_disc = gamma_disc)
    res_sw_ts <- run_sw_ts(env, action_grid, window = window)
    res_exp3 <- run_exp3_ix(env, action_grid)
    res_random <- run_random(env, action_grid)
    
    cum_reward_mat[rep, ] <- c(res_abt$cum_reward, res_ts$cum_reward, res_sw_ucb$cum_reward,
                               res_d_ucb$cum_reward, res_sw_ts$cum_reward, res_exp3$cum_reward,
                               res_random$cum_reward)
    
    cum_regret_cost_mat[rep, ] <- c(res_abt$cum_regret_cost, res_ts$cum_regret_cost,
                                    res_sw_ucb$cum_regret_cost, res_d_ucb$cum_regret_cost,
                                    res_sw_ts$cum_regret_cost, res_exp3$cum_regret_cost,
                                    res_random$cum_regret_cost)
  }
  
  data.frame(
    rep = rep(1:n_rep, times = n_m),
    method = rep(methods, each = n_rep),
    cum_reward = as.vector(cum_reward_mat),
    cum_regret = as.vector(cum_regret_cost_mat)
  )
}

############################################################
# 6. Main run
############################################################

n_rep <- 30
T <- 200
action_grid <- seq(0, 40, by = 2)

results <- run_experiment(n_rep = n_rep, T = T, action_grid = action_grid)

summary_stats <- results %>%
  dplyr::group_by(method) %>%
  dplyr::summarise(
    mean_reward = mean(cum_reward),
    sd_reward   = sd(cum_reward),
    mean_regret = mean(cum_regret),
    sd_regret   = sd(cum_regret),
    .groups = "drop"
  )
print(summary_stats)

wide <- tidyr::pivot_wider(results,
                           id_cols = rep,
                           names_from = method,
                           values_from = c(cum_reward, cum_regret)
)

print(stats::t.test(wide$cum_reward_ABT_SCM, wide$cum_reward_TS, paired = TRUE))
print(stats::t.test(wide$cum_reward_ABT_SCM, wide$cum_reward_SW_UCB, paired = TRUE))
print(stats::t.test(wide$cum_reward_ABT_SCM, wide$cum_reward_D_UCB, paired = TRUE))
print(stats::t.test(wide$cum_reward_ABT_SCM, wide$cum_reward_SW_TS, paired = TRUE))
print(stats::t.test(wide$cum_reward_ABT_SCM, wide$cum_reward_EXP3_IX, paired = TRUE))

print(stats::t.test(wide$cum_regret_ABT_SCM, wide$cum_regret_TS, paired = TRUE))
print(stats::t.test(wide$cum_regret_ABT_SCM, wide$cum_regret_SW_UCB, paired = TRUE))
print(stats::t.test(wide$cum_regret_ABT_SCM, wide$cum_regret_D_UCB, paired = TRUE))
print(stats::t.test(wide$cum_regret_ABT_SCM, wide$cum_regret_SW_TS, paired = TRUE))
print(stats::t.test(wide$cum_regret_ABT_SCM, wide$cum_regret_EXP3_IX, paired = TRUE))

ggplot2::ggplot(results, ggplot2::aes(x = method, y = cum_reward)) +
  ggplot2::geom_boxplot() +
  ggplot2::labs(title = "Cumulative reward", x = "Method", y = "Cumulative reward")

ggplot2::ggplot(results, ggplot2::aes(x = method, y = cum_regret)) +
  ggplot2::geom_boxplot() +
  ggplot2::labs(title = "Cumulative regret (cost space) by method",
                x = "Method", y = "Cumulative regret")

############################################################
# 7. Sensitivity analysis (FIXED: dplyr::select)
############################################################

run_sensitivity_nonstationarity <- function(
    n_rep = 30, T = 200, action_grid = seq(0, 40, by = 2),
    mu0 = 20, sigma_state = 2, sigma_demand = 3,
    warmup = 10, window = 50, gamma_disc = 0.99,
    scenarios = NULL
) {
  if (is.null(scenarios)) {
    scenarios <- tidyr::expand_grid(
      phi = c(0.7, 0.9, 0.98),
      drift_sd = c(0, 3, 7),
      drift_period = c(25, 50),
      sigma_obs = c(1.0, 2.0, 4.0)
    )
    scenarios <- scenarios[seq_len(min(12, nrow(scenarios))), , drop = FALSE]
    scenarios$scenario_id <- seq_len(nrow(scenarios))
    scenarios$scenario_label <- paste0(
      "phi=", scenarios$phi,
      ", drift_sd=", scenarios$drift_sd,
      ", period=", scenarios$drift_period,
      ", sigobs=", scenarios$sigma_obs
    )
  }
  
  all_res <- vector("list", nrow(scenarios))
  for (s in seq_len(nrow(scenarios))) {
    sc <- scenarios[s, , drop = FALSE]
    res <- run_experiment(
      n_rep = n_rep, T = T, action_grid = action_grid,
      phi = sc$phi, mu0 = mu0,
      sigma_state = sigma_state, sigma_demand = sigma_demand, sigma_obs = sc$sigma_obs,
      drift_sd = sc$drift_sd, drift_period = sc$drift_period,
      warmup = warmup, window = window, gamma_disc = gamma_disc
    )
    res$scenario_id <- sc$scenario_id
    res$scenario_label <- sc$scenario_label
    all_res[[s]] <- res
  }
  dplyr::bind_rows(all_res)
}

sens_results <- run_sensitivity_nonstationarity(n_rep = 30, T = 200, action_grid = action_grid)

sens_summary <- sens_results %>%
  dplyr::group_by(scenario_label, method) %>%
  dplyr::summarise(
    mean_reward = mean(cum_reward),
    sd_reward   = sd(cum_reward),
    mean_regret = mean(cum_regret),
    sd_regret   = sd(cum_regret),
    .groups = "drop"
  )
print(sens_summary)

# FIXED HERE:
sens_gap_reward <- sens_results %>%
  dplyr::select(rep, scenario_label, method, cum_reward) %>%
  tidyr::pivot_wider(names_from = method, values_from = cum_reward) %>%
  dplyr::mutate(
    gap_vs_TS      = ABT_SCM - TS,
    gap_vs_SW_UCB  = ABT_SCM - SW_UCB,
    gap_vs_D_UCB   = ABT_SCM - D_UCB,
    gap_vs_SW_TS   = ABT_SCM - SW_TS,
    gap_vs_EXP3_IX = ABT_SCM - EXP3_IX
  ) %>%
  tidyr::pivot_longer(
    cols = dplyr::starts_with("gap_vs_"),
    names_to = "baseline",
    values_to = "reward_gap"
  )

ggplot2::ggplot(sens_gap_reward, ggplot2::aes(x = scenario_label, y = reward_gap)) +
  ggplot2::geom_boxplot() +
  ggplot2::coord_flip() +
  ggplot2::labs(
    title = "Sensitivity: ABT-SCM reward gap across scenarios",
    x = "Scenario (phi, drift, sigma_obs)",
    y = "Cumulative reward gap (ABT - baseline)"
  )

# FIXED HERE:
wilcox_abt_vs_ts <- sens_results %>%
  dplyr::select(rep, scenario_label, method, cum_reward) %>%
  tidyr::pivot_wider(names_from = method, values_from = cum_reward) %>%
  dplyr::group_by(scenario_label) %>%
  dplyr::summarise(
    p_wilcox_abt_vs_ts = stats::wilcox.test(ABT_SCM, TS, paired = TRUE)$p.value,
    .groups = "drop"
  )
print(wilcox_abt_vs_ts)

############################################################
# 8. Network experiments (also namespaced)
############################################################

make_topology <- function(n_nodes, topo = c("chain", "star", "er"), p_er = 0.2) {
  topo <- match.arg(topo)
  if (n_nodes <= 1) stop("n_nodes must be >= 2")
  
  if (topo == "chain") {
    edges <- as.vector(rbind(1:(n_nodes - 1), 2:n_nodes))
    g <- igraph::make_graph(edges = edges, directed = FALSE)
  } else if (topo == "star") {
    g <- igraph::make_star(n_nodes, mode = "undirected", center = 1)
  } else {
    g <- igraph::sample_gnp(n_nodes, p_er, directed = FALSE, loops = FALSE)
    if (igraph::ecount(g) == 0) {
      edges <- as.vector(rbind(1:(n_nodes - 1), 2:n_nodes))
      g <- igraph::make_graph(edges = edges, directed = FALSE)
    }
  }
  g
}

simulate_network_env <- function(
    T, g,
    phi = 0.9, mu0 = 20,
    sigma_state = 2, sigma_demand = 3, sigma_obs = 2,
    drift_sd = 5, drift_period = 50,
    coupling = 0.15
) {
  n <- igraph::vcount(g)
  A <- as.matrix(igraph::as_adjacency_matrix(g, sparse = FALSE))
  deg <- rowSums(A); deg[deg == 0] <- 1
  
  x <- matrix(0, nrow = T, ncol = n)
  y <- matrix(0, nrow = T, ncol = n)
  demand <- matrix(0, nrow = T, ncol = n)
  
  x[1, ] <- rnorm(n, mu0, sigma_state)
  demand[1, ] <- pmax(rnorm(n, x[1, ], sigma_demand), 0)
  y[1, ] <- x[1, ] + rnorm(n, 0, sigma_obs)
  
  for (t in 2:T) {
    drift_vec <- rep(0, n)
    if (drift_period > 0 && (t %% drift_period == 0)) {
      base_shock <- rnorm(n, 0, drift_sd)
      neigh_shock <- (A %*% base_shock) / deg
      drift_vec <- (1 - coupling) * base_shock + coupling * as.numeric(neigh_shock)
    }
    x[t, ] <- phi * x[t - 1, ] + drift_vec + rnorm(n, 0, sigma_state)
    demand[t, ] <- pmax(rnorm(n, x[t, ], sigma_demand), 0)
    y[t, ] <- x[t] + rnorm(n, 0, sigma_obs)
  }
  
  list(x = x, y = y, demand = demand, g = g)
}

run_abt_scm_network <- function(env_net, action_grid,
                                h = 1, b = 1,
                                phi = 0.9, sigma_state = 2, sigma_obs = 2,
                                warmup = 10) {
  T <- nrow(env_net$x)
  n <- ncol(env_net$x)
  
  m_prev <- rep(mean(env_net$demand[1, ]), n)
  P_prev <- rep(10^2, n)
  
  X_hist <- NULL
  reward_hist <- NULL
  
  actions <- matrix(0, nrow = T, ncol = n)
  costs <- numeric(T)
  rewards <- numeric(T)
  regret_cost <- numeric(T)
  
  for (t in 1:T) {
    belief_mean <- numeric(n)
    for (i in 1:n) {
      upd <- kf_update(m_prev[i], P_prev[i], env_net$y[t, i],
                       phi = phi, sigma_state = sigma_state, sigma_obs = sigma_obs)
      belief_mean[i] <- upd$m
      m_prev[i] <- upd$m
      P_prev[i] <- upd$P
    }
    
    a_t <- numeric(n)
    for (i in 1:n) {
      if (is.null(X_hist) || t <= warmup || nrow(X_hist) < 10) {
        a_t[i] <- sample(action_grid, 1)
      } else {
        df_hist <- data.frame(
          reward = reward_hist,
          belief_mean = X_hist[, "belief_mean"],
          action = X_hist[, "action"]
        )
        df_hist$action2 <- df_hist$action^2
        fit <- stats::lm(reward ~ belief_mean + action + action2, data = df_hist)
        
        newdata <- data.frame(
          belief_mean = rep(belief_mean[i], length(action_grid)),
          action = action_grid
        )
        newdata$action2 <- newdata$action^2
        
        pred <- stats::predict(fit, newdata = newdata, se.fit = TRUE)
        beta_t <- 2 * log(t + 1)
        ucb_obj <- pred$fit + sqrt(beta_t) * pred$se.fit
        a_t[i] <- action_grid[which.max(ucb_obj)]
      }
      
      r_i <- reward_function(env_net$demand[t, i], a_t[i], h, b)
      new_row <- c(1, belief_mean[i], a_t[i], a_t[i]^2)
      if (is.null(X_hist)) {
        X_hist <- matrix(new_row, nrow = 1)
        colnames(X_hist) <- c("intercept", "belief_mean", "action", "action2")
      } else {
        X_hist <- rbind(X_hist, new_row)
      }
      reward_hist <- c(reward_hist, r_i)
    }
    
    actions[t, ] <- a_t
    
    c_t <- 0
    c_star <- 0
    for (i in 1:n) {
      c_t <- c_t + cost_function(env_net$demand[t, i], a_t[i], h, b)
      c_star <- c_star + cost_function(env_net$demand[t, i], env_net$x[t, i], h, b)
    }
    
    costs[t] <- c_t
    rewards[t] <- 1 / (1 + c_t)
    regret_cost[t] <- c_t - c_star
  }
  
  list(cum_reward = sum(rewards), cum_regret_cost = sum(regret_cost))
}

run_baseline_network <- function(env_net,
                                 method = c("TS","SW_UCB","D_UCB","SW_TS","EXP3_IX","Random"),
                                 action_grid, h = 1, b = 1,
                                 window = 50, gamma_disc = 0.99) {
  method <- match.arg(method)
  n <- ncol(env_net$x)
  
  cum_reward_nodes <- numeric(n)
  cum_regret_nodes <- numeric(n)
  
  for (i in 1:n) {
    env_i <- list(x = env_net$x[, i], y = env_net$y[, i], demand = env_net$demand[, i])
    res_i <- switch(
      method,
      "TS"      = run_ts(env_i, action_grid, h, b),
      "SW_UCB"  = run_sw_ucb(env_i, action_grid, h, b, window),
      "D_UCB"   = run_d_ucb(env_i, action_grid, h, b, gamma_disc),
      "SW_TS"   = run_sw_ts(env_i, action_grid, h, b, window),
      "EXP3_IX" = run_exp3_ix(env_i, action_grid, h, b),
      "Random"  = run_random(env_i, action_grid, h, b)
    )
    cum_reward_nodes[i] <- res_i$cum_reward
    cum_regret_nodes[i] <- res_i$cum_regret_cost
  }
  
  list(cum_reward = sum(cum_reward_nodes), cum_regret_cost = sum(cum_regret_nodes))
}

run_network_experiment <- function(
    n_rep = 30, T = 200, action_grid = seq(0, 40, by = 2),
    node_sizes = c(5, 10, 20),
    topologies = c("chain", "star", "er"),
    phi = 0.9, mu0 = 20,
    sigma_state = 2, sigma_demand = 3, sigma_obs = 2,
    drift_sd = 5, drift_period = 50,
    coupling = 0.15,
    warmup = 10, window = 50, gamma_disc = 0.99
) {
  methods <- c("ABT_SCM", "TS", "SW_UCB", "D_UCB", "SW_TS", "EXP3_IX", "Random")
  out <- list()
  idx <- 1
  
  for (n_nodes in node_sizes) {
    for (topo in topologies) {
      g <- make_topology(n_nodes, topo = topo, p_er = 0.2)
      
      for (rep in 1:n_rep) {
        env_net <- simulate_network_env(
          T = T, g = g,
          phi = phi, mu0 = mu0,
          sigma_state = sigma_state, sigma_demand = sigma_demand, sigma_obs = sigma_obs,
          drift_sd = drift_sd, drift_period = drift_period,
          coupling = coupling
        )
        
        res_abt <- run_abt_scm_network(env_net, action_grid, warmup = warmup)
        
        base_res <- lapply(methods[-1], function(m) {
          run_baseline_network(env_net, method = m, action_grid = action_grid,
                               window = window, gamma_disc = gamma_disc)
        })
        names(base_res) <- methods[-1]
        
        for (m in methods) {
          if (m == "ABT_SCM") {
            out[[idx]] <- data.frame(
              rep = rep, method = m, n_nodes = n_nodes, topology = topo,
              cum_reward = res_abt$cum_reward,
              cum_regret = res_abt$cum_regret_cost
            )
          } else {
            out[[idx]] <- data.frame(
              rep = rep, method = m, n_nodes = n_nodes, topology = topo,
              cum_reward = base_res[[m]]$cum_reward,
              cum_regret = base_res[[m]]$cum_regret_cost
            )
          }
          idx <- idx + 1
        }
      }
    }
  }
  
  dplyr::bind_rows(out)
}

net_results <- run_network_experiment(n_rep = 30, T = 200, action_grid = action_grid)

net_summary <- net_results %>%
  dplyr::group_by(n_nodes, topology, method) %>%
  dplyr::summarise(
    mean_reward = mean(cum_reward),
    sd_reward   = sd(cum_reward),
    mean_regret = mean(cum_regret),
    sd_regret   = sd(cum_regret),
    .groups = "drop"
  )
print(net_summary)

ggplot2::ggplot(net_results, ggplot2::aes(x = method, y = cum_reward)) +
  ggplot2::geom_boxplot() +
  ggplot2::facet_grid(topology ~ n_nodes, scales = "free_y") +
  ggplot2::labs(title = "Network robustness: cumulative reward across sizes/topologies",
                x = "Method", y = "Cumulative reward")

############################################################
# 9. Robustness checks (kept from prior version; namespacing ok)
############################################################

simulate_latent_process_heavytail <- function(T,
                                              phi = 0.9,
                                              mu0 = 20,
                                              sigma_state = 2,
                                              sigma_demand = 3,
                                              sigma_obs = 2,
                                              drift_sd = 5,
                                              drift_period = 50,
                                              df_t = 3) {
  x <- numeric(T); y <- numeric(T); demand <- numeric(T)
  
  x[1] <- rnorm(1, mu0, sigma_state)
  demand[1] <- max(x[1] + (sigma_demand * rt(1, df = df_t)), 0)
  y[1] <- x[1] + rnorm(1, 0, sigma_obs)
  
  for (t in 2:T) {
    drift <- ifelse(drift_period > 0 && (t %% drift_period == 0),
                    rnorm(1, 0, drift_sd), 0)
    x[t] <- phi * x[t - 1] + drift + rnorm(1, 0, sigma_state)
    demand[t] <- max(x[t] + (sigma_demand * rt(1, df = df_t)), 0)
    y[t] <- x[t] + rnorm(1, 0, sigma_obs)
  }
  list(x = x, y = y, demand = demand)
}

reward_function_alt <- function(demand, action, h = 1, b = 1,
                                mode = c("inv_cost", "exp_cost")) {
  mode <- match.arg(mode)
  cost <- cost_function(demand, action, h, b)
  if (mode == "inv_cost") 1 / (1 + cost) else exp(-0.1 * cost)
}

run_robustness_suite <- function(n_rep = 30,
                                 T = 200,
                                 action_grid = seq(0, 40, by = 2)) {
  configs <- tibble::tibble(
    config = c("baseline", "heavy_tail_df3", "asym_cost_h2_b1", "alt_reward_exp"),
    heavy_tail  = c(FALSE, TRUE,  FALSE, FALSE),
    h           = c(1,     1,     2,     1),
    b           = c(1,     1,     1,     1),
    reward_mode = c("inv_cost","inv_cost","inv_cost","exp_cost")
  )
  
  methods <- c("ABT_SCM","TS","SW_UCB","D_UCB","SW_TS","EXP3_IX","Random")
  all_res <- list()
  idx <- 1
  
  recompute_cum_reward <- function(env, actions_vec, h, b, reward_mode) {
    sum(vapply(seq_along(actions_vec), function(t) {
      reward_function_alt(env$demand[t], actions_vec[t], h = h, b = b, mode = reward_mode)
    }, numeric(1)))
  }
  
  for (cidx in 1:nrow(configs)) {
    cfg <- configs[cidx, ]
    
    for (rep in 1:n_rep) {
      env <- if (cfg$heavy_tail) simulate_latent_process_heavytail(T = T) else simulate_latent_process(T = T)
      
      res_abt <- run_abt_scm(env, action_grid, h = cfg$h, b = cfg$b)
      res_ts  <- run_ts(env, action_grid, h = cfg$h, b = cfg$b)
      res_sw  <- run_sw_ucb(env, action_grid, h = cfg$h, b = cfg$b)
      res_du  <- run_d_ucb(env, action_grid, h = cfg$h, b = cfg$b)
      res_swt <- run_sw_ts(env, action_grid, h = cfg$h, b = cfg$b)
      res_ex  <- run_exp3_ix(env, action_grid, h = cfg$h, b = cfg$b)
      res_ra  <- run_random(env, action_grid, h = cfg$h, b = cfg$b)
      
      if (cfg$reward_mode != "inv_cost") {
        res_abt$cum_reward <- recompute_cum_reward(env, res_abt$actions, cfg$h, cfg$b, cfg$reward_mode)
        res_ts$cum_reward  <- recompute_cum_reward(env, res_ts$actions,  cfg$h, cfg$b, cfg$reward_mode)
        res_sw$cum_reward  <- recompute_cum_reward(env, res_sw$actions,  cfg$h, cfg$b, cfg$reward_mode)
        res_du$cum_reward  <- recompute_cum_reward(env, res_du$actions,  cfg$h, cfg$b, cfg$reward_mode)
        res_swt$cum_reward <- recompute_cum_reward(env, res_swt$actions, cfg$h, cfg$b, cfg$reward_mode)
        res_ex$cum_reward  <- recompute_cum_reward(env, res_ex$actions,  cfg$h, cfg$b, cfg$reward_mode)
        res_ra$cum_reward  <- recompute_cum_reward(env, res_ra$actions,  cfg$h, cfg$b, cfg$reward_mode)
      }
      
      res_list <- list(ABT_SCM=res_abt, TS=res_ts, SW_UCB=res_sw, D_UCB=res_du, SW_TS=res_swt, EXP3_IX=res_ex, Random=res_ra)
      
      for (m in methods) {
        all_res[[idx]] <- data.frame(
          config = cfg$config,
          rep = rep,
          method = m,
          cum_reward = res_list[[m]]$cum_reward,
          cum_regret = res_list[[m]]$cum_regret_cost
        )
        idx <- idx + 1
      }
    }
  }
  
  dplyr::bind_rows(all_res)
}

rob_results <- run_robustness_suite(n_rep = 30, T = 200, action_grid = action_grid)

rob_summary <- rob_results %>%
  dplyr::group_by(config, method) %>%
  dplyr::summarise(
    mean_reward = mean(cum_reward),
    sd_reward   = sd(cum_reward),
    mean_regret = mean(cum_regret),
    sd_regret   = sd(cum_regret),
    .groups = "drop"
  )
print(rob_summary)

ggplot2::ggplot(rob_results, ggplot2::aes(x = method, y = cum_reward)) +
  ggplot2::geom_boxplot() +
  ggplot2::facet_wrap(~ config, scales = "free_y") +
  ggplot2::labs(title = "Robustness checks: cumulative reward under alternative assumptions",
                x = "Method", y = "Cumulative reward")

